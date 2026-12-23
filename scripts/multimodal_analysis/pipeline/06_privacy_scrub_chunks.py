"""Redact personal information from fused chunks."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

Path(config.CACHE_DIR).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(config.CACHE_DIR))

import torch  # noqa: E402
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline  # noqa: E402

from common import privacy_ner, text_chunking  # noqa: E402

_KNOWN_PREFIXES = (text_chunking.TRANSCRIPT_PREFIX, text_chunking.CAPTIONS_PREFIX)


def load_fused_chunks(path: Path) -> list[dict]:
    # Load one JSON object per video while preserving the chunk schema.
    payloads = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                payloads.append(json.loads(line))
    return payloads


def split_lines(fused_text: str) -> list[tuple[str, str]]:
    'Splits fused_text into (prefix, body) pairs, one per \'\\n\'-separated line -- prefix is TRANSCRIPT_PREFIX/CAPTIONS_PREFIX if the line starts with one of them, else "".'
    # Separate structural prefixes so they are preserved during redaction.
    parts = []
    for line in fused_text.split("\n"):
        prefix = next((p for p in _KNOWN_PREFIXES if line.startswith(p)), "")
        parts.append((prefix, line[len(prefix):]))
    return parts


def join_lines(parts: list[tuple[str, str]]) -> str:
    # Restore the original prefixes after the text bodies have been scrubbed.
    return "\n".join(prefix + body for prefix, body in parts)


def main():
    # Apply regex and NER redaction without changing the JSONL schema.
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True, choices=[e["key"] for e in config.CAPTION_VLM_MODELS],
                         help="Which stage-5 fused_chunks_{model_key}.jsonl to scrub in place.")
    args = parser.parse_args()

    path = config.DATA_DIR / f"fused_chunks_{args.model_key}.jsonl"
    print(f"Loading {path}...")
    payloads = load_fused_chunks(path)
    n_chunks = sum(len(p["chunks"]) for p in payloads)
    print(f"Loaded {len(payloads)} videos, {n_chunks} chunks")

    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading NER model {config.PRIVACY_NER_MODEL_NAME} on {'GPU' if device == 0 else 'CPU'}...")
    tokenizer = AutoTokenizer.from_pretrained(config.PRIVACY_NER_MODEL_NAME, cache_dir=config.CACHE_DIR)
    model = AutoModelForTokenClassification.from_pretrained(config.PRIVACY_NER_MODEL_NAME, cache_dir=config.CACHE_DIR)
    ner_pipeline = pipeline(
        "ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=device,
    )

    chunk_line_parts = [split_lines(chunk["fused_text"]) for p in payloads for chunk in p["chunks"]]
    bodies = [body for parts in chunk_line_parts for _, body in parts]

    start = time.time()
    bodies = privacy_ner.scrub_structured_pii(
        bodies,
        min_phone_digits=config.PRIVACY_REGEX_MIN_PHONE_DIGITS,
        min_digit_run=config.PRIVACY_REGEX_MIN_DIGIT_RUN,
    )
    print(f"Regex-scrubbed emails/URLs/HTML/emojis/numbers from {len(bodies)} lines in {time.time() - start:.1f}s")

    start = time.time()
    redacted_bodies = privacy_ner.redact_texts(
        bodies, ner_pipeline,
        entity_types=config.PRIVACY_NER_ENTITY_TYPES,
        score_threshold=config.PRIVACY_NER_SCORE_THRESHOLD,
        window_max_chars=config.PRIVACY_NER_WINDOW_MAX_CHARS,
        batch_size=config.PRIVACY_NER_BATCH_SIZE,
    )
    print(f"Redacted {n_chunks} chunks ({len(bodies)} lines) in {time.time() - start:.1f}s")

    n_redacted_chunks = 0
    body_i = 0
    chunk_i = 0
    for p in payloads:
        for chunk in p["chunks"]:
            parts = chunk_line_parts[chunk_i]
            new_parts = []
            for prefix, _ in parts:
                new_parts.append((prefix, redacted_bodies[body_i]))
                body_i += 1
            new_text = join_lines(new_parts)
            if new_text != chunk["fused_text"]:
                n_redacted_chunks += 1
            chunk["fused_text"] = new_text
            chunk_i += 1
    print(f"{n_redacted_chunks}/{n_chunks} chunks had at least one entity redacted")

    # Replace the input atomically after all redaction succeeds.
    tmp_path = path.with_suffix(".jsonl.tmp")
    with open(tmp_path, "w") as f:
        for p in payloads:
            f.write(json.dumps(p) + "\n")
    tmp_path.replace(path)
    print(f"Overwrote {path} with redacted fused_text")


if __name__ == "__main__":
    main()
