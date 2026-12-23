"""Provide a common interface for local and hosted LLM inference."""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from . import config

load_dotenv()

Path(config.CACHE_DIR).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(config.CACHE_DIR))

_vllm_engines: dict[str, object] = {}


def _get_vllm_engine(hf_name: str):
    # Cache one local engine per model so repeated calls reuse the loaded weights.
    if hf_name not in _vllm_engines:
        from vllm import LLM
        print(f"[llm_chat] loading {hf_name} into a local vLLM engine...")
        _vllm_engines[hf_name] = LLM(model=hf_name, trust_remote_code=True, download_dir=str(config.CACHE_DIR))
    return _vllm_engines[hf_name]


def _chat_batch_vllm_local(messages_list: list[list[dict]], hf_name: str, max_tokens: int) -> list[str]:
    # Use deterministic local generation for every conversation in the batch.
    from vllm import SamplingParams
    llm = _get_vllm_engine(hf_name)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.chat(messages_list, sampling_params=params, use_tqdm=False)
    return [out.outputs[0].text for out in outputs]


_aitta_client = None
_aitta_client_lock = threading.Lock()


def _get_aitta_client():
    # Create the Aitta client lazily and share it across worker threads.
    global _aitta_client
    if _aitta_client is None:
        with _aitta_client_lock:
            if _aitta_client is None:
                import openai
                token = os.environ["AITTA_API_TOKEN"]
                _aitta_client = openai.OpenAI(api_key=token, base_url=config.AITTA_BASE_URL)
    return _aitta_client


def _chat_one_aitta(messages: list[dict], hf_name: str, max_tokens: int) -> str:
    'Never raises: nothing gets written to disk until the whole batch returns (see 08_ensemble_label_chunks.py), so one permanently-failing request must not lose every already-completed classification with it.'
    # Retry rate limits and turn permanent request failures into empty responses.
    client = _get_aitta_client()
    for attempt in range(config.AITTA_MAX_RETRIES):
        try:
            resp = client.chat.completions.create(
                model=hf_name, messages=messages, max_tokens=max_tokens, temperature=0.0,
            )
            choice = resp.choices[0]
            if choice.finish_reason == "length":
                print(f"[llm_chat] Aitta response from {hf_name} hit max_tokens={max_tokens} "
                      f"(finish_reason=length, content length={len(choice.message.content or '')})")
            return choice.message.content or ""
        except Exception as e:
            is_rate_limited = "429" in str(e)
            if is_rate_limited and attempt < config.AITTA_MAX_RETRIES - 1:
                print(f"[llm_chat] Aitta rate-limited (attempt {attempt + 1}/{config.AITTA_MAX_RETRIES}), "
                      f"waiting {config.AITTA_RATE_LIMIT_BACKOFF_SECONDS}s...")
                time.sleep(config.AITTA_RATE_LIMIT_BACKOFF_SECONDS)
                continue
            print(f"[llm_chat] Aitta request to {hf_name} failed, skipping this item: {e}")
            return ""
    return ""


def _chat_batch_aitta(messages_list: list[list[dict]], hf_name: str, max_tokens: int) -> list[str]:
    # Preserve input order while requests finish concurrently.
    results: list[str] = [""] * len(messages_list)
    start = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=config.AITTA_MAX_CONCURRENT_REQUESTS) as pool:
        future_to_index = {
            pool.submit(_chat_one_aitta, messages, hf_name, max_tokens): i
            for i, messages in enumerate(messages_list)
        }
        for future in as_completed(future_to_index):
            i = future_to_index[future]
            results[i] = future.result()
            completed += 1
            if completed % 25 == 0 or completed == len(messages_list):
                elapsed = time.time() - start
                print(f"[llm_chat] {hf_name}: {completed}/{len(messages_list)} requests done "
                      f"({elapsed:.0f}s elapsed, {elapsed / completed:.2f}s/req)", flush=True)
    return results


def chat_batch(messages_list: list[list[dict]], model_entry: dict, max_tokens: int) -> list[str]:
    'messages_list: one OpenAI-style conversation (list of {"role", "content"} dicts) per item.'
    # Select the configured local or hosted inference backend.
    if not messages_list:
        return []
    backend = model_entry["backend"]
    if backend == "vllm_local":
        return _chat_batch_vllm_local(messages_list, model_entry["hf_name"], max_tokens)
    elif backend == "aitta":
        return _chat_batch_aitta(messages_list, model_entry["hf_name"], max_tokens)
    raise ValueError(f"Unknown backend {backend!r} for model {model_entry['key']!r}")


def chat(messages: list[dict], model_entry: dict, max_tokens: int) -> str:
    'Single-conversation convenience wrapper around chat_batch(), for call sites (e.g.'
    # Reuse the batch interface for a single conversation.
    return chat_batch([messages], model_entry, max_tokens)[0]
