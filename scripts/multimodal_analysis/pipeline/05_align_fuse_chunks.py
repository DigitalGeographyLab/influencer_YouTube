"""Align transcripts and frame captions into fused multimodal chunks."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common.text_chunking import FrameCaption, TranscriptSegment, build_fused_chunks


def load_clip_text(device: str):
    # Load CLIP’s text tokenizer and model for caption similarity checks.
    tokenizer = CLIPTokenizerFast.from_pretrained(config.CLIP_MODEL_NAME, cache_dir=config.CACHE_DIR)
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME, cache_dir=config.CACHE_DIR).to(device).eval()
    return tokenizer, model


def make_embed_fn(tokenizer, model, device: str):
    @torch.no_grad()
    # Return normalized text embeddings on CPU for NumPy comparisons.
    def embed_fn(texts: list[str]) -> np.ndarray:
        inputs = tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        outputs = model.get_text_features(**inputs)
        features = outputs.pooler_output if hasattr(outputs, "pooler_output") else outputs
        features = torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().numpy()

    return embed_fn


def alignment_score(transcript_text: str, captions: list[str], embed_fn) -> float | None:
    # Measure mean caption-to-transcript similarity when both modalities exist.
    if not transcript_text.strip() or not captions:
        return None
    embeddings = embed_fn([transcript_text] + captions)
    transcript_emb, caption_embs = embeddings[0], embeddings[1:]
    return float(np.mean(caption_embs @ transcript_emb))


def load_transcripts() -> dict[str, dict]:
    "Reads TRANSCRIPTS_JSONL (one JSON object per video, written by 01_transcribe_videos.py) into a {video_id: payload} dict, once up front, rather than opening a per-video file inside process_video's per-video loop."
    # Load transcript records once and index them by video ID.
    if not config.TRANSCRIPTS_JSONL.exists():
        return {}
    transcripts = {}
    with open(config.TRANSCRIPTS_JSONL) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            transcripts[payload["video_id"]] = payload
    return transcripts


def load_captions(model_key: str) -> dict[str, list[dict]]:
    "Reads data/multimodal/frame_captions_{model_key}.jsonl (one JSON object per video, written by 04_frame_captioning.py's --merge_only) into a {video_id: shots} dict, once up front, rather than opening a per-video file inside process_video's per-video loop -- same rationale as load_transcripts() above."
    # Load the selected VLM’s caption records once and index them by video ID.
    path = config.CAPTIONS_DIR.parent / f"frame_captions_{model_key}.jsonl"
    if not path.exists():
        return {}
    captions = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            captions[payload["video_id"]] = payload["shots"]
    return captions


def process_video(video_id: str, embed_fn, transcripts: dict[str, dict], captions: dict[str, list[dict]]) -> list[dict]:
    # Build shot-aware windows and discard chunks without transcript or captions.
    transcript_payload = transcripts.get(video_id)
    shots = captions.get(video_id)
    if transcript_payload is None and shots is None:
        return []

    segments = []
    if transcript_payload is not None:
        segments = [
            TranscriptSegment(start=s["start"], end=s["end"], text=s["text"])
            for s in transcript_payload["segments"]
        ]
    frame_captions = [
        FrameCaption(
            start=c["start"], end=c["end"], shot_index=c["shot_index"],
            frame_names=c["frame_names"], caption=c["caption"],
        )
        for c in (shots or [])
    ]

    chunks = build_fused_chunks(
        segments=segments,
        frame_captions=frame_captions,
        video_id=video_id,
        window_seconds=config.CHUNK_WINDOW_SECONDS,
        embed_fn=embed_fn,
        dedup_threshold=config.CAPTION_DEDUP_WITHIN_CHUNK_THRESHOLD,
    )

    out = []
    for c in chunks:
        out.append({
            "video_id": c.video_id,
            "chunk_index": c.chunk_index,
            "start": c.start,
            "end": c.end,
            "fused_text": c.fused_text,
            "alignment_score": alignment_score(c.transcript_text, c.captions, embed_fn),
        })
    return out


def main():
    # Write one JSONL record per video with non-empty fused chunks.
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True, choices=[e["key"] for e in config.CAPTION_VLM_MODELS],
                         help="Which stage-4 VLM's captions to fuse (data/multimodal/frame_captions_{model_key}.jsonl).")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP text tower on {device}...")
    tokenizer, model = load_clip_text(device)
    embed_fn = make_embed_fn(tokenizer, model, device)

    df = pd.read_csv(config.VIDEOS_CSV)
    video_ids = df["video_id"].tolist()

    transcripts = load_transcripts()
    print(f"Loaded transcripts for {len(transcripts)} videos from {config.TRANSCRIPTS_JSONL}")

    captions = load_captions(args.model_key)
    print(f"Loaded captions for {len(captions)} videos from "
          f"{config.CAPTIONS_DIR.parent / ('frame_captions_' + args.model_key + '.jsonl')}")

    out_path = config.DATA_DIR / f"fused_chunks_{args.model_key}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    n_done = 0
    with open(out_path, "w") as out:
        for vid in video_ids:
            chunks = process_video(vid, embed_fn, transcripts, captions)
            if chunks:
                print(f"{vid}: {len(chunks)} fused chunks")
                n_done += 1
                # Flush each completed video to the fused JSONL output.
                out.write(json.dumps({"video_id": vid, "chunks": chunks}) + "\n")
                out.flush()

    print(f"Fused chunks for {n_done} videos in {time.time() - start:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
