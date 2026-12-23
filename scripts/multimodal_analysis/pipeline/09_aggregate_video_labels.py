"""Aggregate chunk labels into video-level ensemble votes."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config


def load_chunk_records(path: Path) -> tuple[dict[str, dict[int, set[str]]], set[str]]:
    'chunk_labels/{taxonomy}/{model_key}.json -> ({video_id: {chunk_index: set(labels)}}, videos with at least one record).'
    # Group each model’s labels by video and chunk index.
    if not path.exists():
        return {}, set()
    records = json.loads(path.read_text())
    by_video = defaultdict(dict)
    for rec in records:
        by_video[rec["video_id"]][rec["chunk_index"]] = set(rec["labels"])
    return dict(by_video), set(by_video)


def video_label_sets(by_video: dict[str, dict[int, set[str]]]) -> dict[str, set[str]]:
    "Any-chunk union: the model's video-level opinion on each video -- identical merge rule for both taxonomies (see module docstring)."
    # Take the union of chunk labels as each model’s video-level prediction.
    return {vid: set().union(*chunks.values()) if chunks else set()
            for vid, chunks in by_video.items()}


def load_chunk_counts(vlm_model_key: str) -> dict[str, int]:
    "Videos that have fused chunks -- the coverage denominator for model inclusion (a model can't have labeled a video that has no chunks)."
    # Use fused chunks as the denominator for model coverage.
    path = config.DATA_DIR / f"fused_chunks_{vlm_model_key}.jsonl"
    counts = {}
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    payload = json.loads(line)
                    counts[payload["video_id"]] = len(payload["chunks"])
    return counts


def run(vlm_model_key: str):
    # Aggregate each model’s chunks, then apply cross-model vote thresholds.
    df_videos = pd.read_csv(config.VIDEOS_CSV)
    csv_video_ids = df_videos["video_id"].tolist()
    chunk_counts = load_chunk_counts(vlm_model_key)
    videos_with_chunks = set(chunk_counts)
    print(f"{len(videos_with_chunks)}/{len(csv_video_ids)} videos have fused chunks")

    model_keys = [e["key"] for e in config.ENSEMBLE_MODELS]

    chunk_records = {name: {} for name in config.TAXONOMIES}
    processed = {name: {} for name in config.TAXONOMIES}
    for mk in model_keys:
        for name in config.TAXONOMIES:
            by_video, vids = load_chunk_records(config.CHUNK_LABELS_DIR / name / f"{mk}.json")
            chunk_records[name][mk] = by_video
            processed[name][mk] = vids

    n_with_chunks = len(videos_with_chunks)
    included, excluded = [], []
    # Exclude models that processed too few videos with fused chunks.
    for mk in model_keys:
        min_coverage = min(
            (len(processed[name][mk]) / n_with_chunks if n_with_chunks else 0.0)
            for name in config.TAXONOMIES
        )
        (included if min_coverage >= config.ENSEMBLE_MODEL_MIN_COVERAGE else excluded).append(mk)
    n_models = len(included)
    print(f"included {n_models}/{len(model_keys)} models: {included}"
          + (f" | excluded (below coverage): {excluded}" if excluded else ""))

    out_dir = config.VIDEO_LABELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for taxonomy_name in config.TAXONOMIES:
        if not included:
            print(f"[{taxonomy_name}] no included models -- skipping")
            continue
        per_model = {mk: video_label_sets(chunk_records[taxonomy_name][mk]) for mk in included}
        common = sorted(videos_with_chunks.intersection(*[processed[taxonomy_name][mk] for mk in included]))
        print(f"[{taxonomy_name}] {len(common)} common videos across {n_models} included models")

        # Write a separate label set for every possible vote threshold.
        for min_votes in range(1, n_models + 1):
            result = {}
            for vid in common:
                counts = defaultdict(int)
                for mk in included:
                    for label in per_model[mk].get(vid, set()):
                        counts[label] += 1
                result[vid] = sorted(l for l, c in counts.items() if c >= min_votes)
            series = pd.Series(result, name=f"{taxonomy_name}_vote{min_votes}of{n_models}")
            series = series.reindex(csv_video_ids).apply(lambda x: x if isinstance(x, list) else [])
            series.to_pickle(out_dir / f"{taxonomy_name}_vote{min_votes}of{n_models}.pkl")

        print(f"[{taxonomy_name}] wrote vote1of{n_models}..{n_models}of{n_models} -> {out_dir}")


def main():
    # Select the caption source used to determine video coverage.
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlm_model_key", default="qwen3_vl",
                        help="Which fused_chunks_{vlm_model_key}.jsonl provides the chunk-count "
                             "denominator for model inclusion -- whichever stage-4/5 VLM was used.")
    args = parser.parse_args()
    run(args.vlm_model_key)


if __name__ == "__main__":
    main()
