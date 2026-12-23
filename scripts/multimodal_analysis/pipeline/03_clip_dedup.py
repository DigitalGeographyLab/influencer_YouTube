"""Remove near-duplicate keyframes with CLIP embeddings."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import allas_utils, config, keyframe_io


def load_clip(device: str):
    # Load the CLIP image processor and model onto the selected device.
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME, cache_dir=config.CACHE_DIR)
    model = CLIPModel.from_pretrained(config.CLIP_MODEL_NAME, cache_dir=config.CACHE_DIR).to(device).eval()
    return processor, model


@torch.no_grad()
def embed_images(images: list[Image.Image], processor, model, device: str) -> torch.Tensor:
    # Normalize image embeddings for cosine-similarity comparisons.
    inputs = processor(images=images, return_tensors="pt").to(device)
    features = model.get_image_features(**inputs)
    return torch.nn.functional.normalize(features, dim=-1)


def dedup_video(video_id: str, conn, processor, model, device: str) -> int:
    # Compare CLIP embeddings and keep only non-duplicate keyframes.
    shard_bytes = keyframe_io.download_shard(conn, video_id)
    if shard_bytes is None:
        return 0
    shot_records, frame_bytes = keyframe_io.read_shard(shard_bytes, video_id)
    if not shot_records:
        return 0

    decoded = keyframe_io.decode_images(frame_bytes, [rec["frame_name"] for rec in shot_records])
    kept_records = [rec for rec in shot_records if rec["frame_name"] in decoded]
    images = [decoded[rec["frame_name"]] for rec in kept_records]

    if not images:
        return 0

    embeddings = embed_images(images, processor, model, device)

    keep_idx = []
    for i in range(len(kept_records)):
        is_dup = False
        for j in keep_idx:
            sim = float(embeddings[i] @ embeddings[j])
            if sim >= config.CLIP_DEDUP_SIMILARITY_THRESHOLD:
                is_dup = True
                break
        if not is_dup:
            keep_idx.append(i)

    filtered = [kept_records[i] for i in keep_idx]

    # Replace the original archive with the deduplicated subset.
    new_shard_bytes = keyframe_io.build_shard_bytes(video_id, filtered, frame_bytes)
    if not keyframe_io.upload_shard(conn, video_id, new_shard_bytes):
        print(f"[allas] failed to upload deduplicated shard for {video_id}")

    return len(filtered)


def main():
    # Process every configured video and skip missing or empty archives.
    import pandas as pd

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP on {device}...")
    processor, model = load_clip(device)

    df = pd.read_csv(config.VIDEOS_CSV)
    video_ids = df["video_id"].tolist()

    print(f"Deduping keyframes for up to {len(video_ids)} videos "
          f"(videos without a keyframe tar in Allas yet are skipped)")

    conn = allas_utils.connect_to_allas()
    start = time.time()
    n_skipped = 0
    with tqdm(total=len(video_ids), desc="Videos", unit="video") as pbar:
        for vid in video_ids:
            n_kept = dedup_video(vid, conn, processor, model, device)
            if n_kept:
                tqdm.write(f"{vid}: kept {n_kept} keyframes")
            else:
                n_skipped += 1
            pbar.set_postfix(skipped=n_skipped)
            pbar.update(1)

    print(f"Done in {time.time() - start:.1f}s -- {n_skipped} videos skipped (no tar / no keyframes)")


if __name__ == "__main__":
    main()
