"""Caption shot-bundled keyframes with a vision-language model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
from PIL import Image
from transformers import AutoProcessor, LlavaNextForConditionalGeneration, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import allas_utils, config, keyframe_io
from common.shot_detection import group_by_shot

MODEL_CLASSES = {
    "llava_next": LlavaNextForConditionalGeneration,
    "qwen3_vl": Qwen3VLForConditionalGeneration,
}


def get_model_entry(model_key: str) -> dict:
    # Resolve the VLM checkpoint and input family from the configuration.
    for entry in config.CAPTION_VLM_MODELS:
        if entry["key"] == model_key:
            return entry
    raise ValueError(f"Unknown model_key {model_key!r}. Options: {[e['key'] for e in config.CAPTION_VLM_MODELS]}")


def build_inputs_llava_next(images: list[Image.Image], processor, device: str):
    # Use LLaVA-NeXT’s multi-image prompt convention.
    conversation = [{
        "role": "user",
        "content": [{"type": "image"} for _ in images] + [
            {"type": "text", "text": f"{config.CAPTION_SYSTEM_PROMPT}\n\n{config.CAPTION_USER_PROMPT}"}
        ],
    }]
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    return processor(images=images, text=prompt, return_tensors="pt").to(device)


def build_inputs_qwen3_vl(images: list[Image.Image], processor, device: str):
    # Use Qwen3-VL’s system and image-message convention.
    messages = [
        {"role": "system", "content": config.CAPTION_SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image", "image": img} for img in images] + [
            {"type": "text", "text": config.CAPTION_USER_PROMPT}
        ]},
    ]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[prompt], images=images, return_tensors="pt").to(device)


INPUT_BUILDERS = {
    "llava_next": build_inputs_llava_next,
    "qwen3_vl": build_inputs_qwen3_vl,
}


def caption_shot(images: list[Image.Image], family: str, processor, model, device: str) -> str:
    # Generate a deterministic caption and remove the input prompt tokens.
    inputs = INPUT_BUILDERS[family](images, processor, device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=config.CAPTION_MAX_NEW_TOKENS, do_sample=False)

    trimmed = output_ids[0][inputs.input_ids.shape[1]:]
    return processor.decode(trimmed, skip_special_tokens=True).strip()


def worker(rank: int, world_size: int, video_ids: list[str], model_key: str, chunk_index: int):
    # Process this worker’s video subset and write a model-specific caption shard.
    device = f"cuda:{rank}"
    shard = video_ids[rank::world_size]

    model_entry = get_model_entry(model_key)
    model_class = MODEL_CLASSES[model_entry["family"]]
    print(f"[GPU {rank}] loading {model_entry['hf_name']} ({model_key}) ...")
    processor = AutoProcessor.from_pretrained(model_entry["hf_name"], cache_dir=config.CACHE_DIR)
    model = model_class.from_pretrained(
        model_entry["hf_name"], cache_dir=config.CACHE_DIR, torch_dtype=torch.float16
    ).to(device).eval()

    conn = allas_utils.connect_to_allas()
    out_dir = config.CAPTIONS_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / f"shard_{chunk_index}_{rank}.jsonl", "w") as shard_f:
        for video_id in shard:
            shard_bytes = keyframe_io.download_shard(conn, video_id)
            if shard_bytes is None:
                continue
            records, frame_bytes = keyframe_io.read_shard(shard_bytes, video_id)
            if not records:
                continue

            results = []
            for shot_records in group_by_shot(records):
                decoded = keyframe_io.decode_images(frame_bytes, [rec["frame_name"] for rec in shot_records])
                images = [decoded[rec["frame_name"]] for rec in shot_records if rec["frame_name"] in decoded]
                if not images:
                    continue

                try:
                    caption = caption_shot(images, model_entry["family"], processor, model, device)
                except Exception as e:
                    print(f"[GPU {rank}] {video_id} shot {shot_records[0]['shot_index']} failed: {e}")
                    continue

                results.append({
                    "shot_index": shot_records[0]["shot_index"],
                    "start": shot_records[0]["start"],
                    "end": shot_records[-1]["end"],
                    "frame_names": [r["frame_name"] for r in shot_records],
                    "caption": caption,
                })

            # Flush after every video so completed work survives a later failure.
            shard_f.write(json.dumps({"video_id": video_id, "shots": results}) + "\n")
            shard_f.flush()
            print(f"[GPU {rank}] {video_id}: captioned {len(results)} shots")


def merge_shards(model_key: str):
    "Concatenates every chunk's shard files into the single data/multimodal/frame_captions_{model_key}.jsonl (a sibling of transcripts_whisper.jsonl, not nested under CAPTIONS_DIR -- that directory is only ever a staging area for in-progress shards) and removes them, then removes CAPTIONS_DIR itself once it's empty (i.e."
    # Merge completed shards and remove their temporary staging files.
    shard_dir = config.CAPTIONS_DIR / model_key
    shard_paths = sorted(shard_dir.glob("shard_*.jsonl"))
    merged_path = config.CAPTIONS_DIR.parent / f"frame_captions_{model_key}.jsonl"
    with open(merged_path, "w") as out_f:
        for shard_path in shard_paths:
            out_f.write(shard_path.read_text())
    for shard_path in shard_paths:
        shard_path.unlink()
    shard_dir.rmdir()
    try:
        config.CAPTIONS_DIR.rmdir()
    except OSError:
        pass
    print(f"Merged {len(shard_paths)} shards -> {merged_path}")


def main():
    # Split videos across jobs and GPUs, or merge existing shards with --merge_only.
    import pandas as pd

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True, choices=[e["key"] for e in config.CAPTION_VLM_MODELS])
    parser.add_argument("--chunk_index", type=int, default=0,
                         help="0-based index of this job's slice of videos (SLURM_ARRAY_TASK_ID); "
                              "this job only processes video_ids[chunk_index::num_chunks].")
    parser.add_argument("--num_chunks", type=int, default=1,
                         help="Total number of independent jobs video_ids is split across.")
    parser.add_argument("--merge_only", action="store_true",
                         help="Skip GPU captioning entirely; just merge every chunk's shard files "
                              "(run once, without --gres, after all --chunk_index jobs finish).")
    args = parser.parse_args()

    if args.merge_only:
        merge_shards(args.model_key)
        return

    df = pd.read_csv(config.VIDEOS_CSV)
    video_ids = df["video_id"].tolist()
    video_ids = video_ids[args.chunk_index::args.num_chunks]
    print(f"Captioning shots for {len(video_ids)} videos (chunk {args.chunk_index}/{args.num_chunks}) "
          f"with {args.model_key} (videos without a keyframe tar in Allas yet are skipped)")

    n_gpus = torch.cuda.device_count()
    print(f"Detected {n_gpus} GPUs")
    if n_gpus == 0:
        raise RuntimeError("Stage 4 requires at least one GPU; run on a CSC gpu partition node.")

    start = time.time()
    mp.spawn(worker, args=(n_gpus, video_ids, args.model_key, args.chunk_index), nprocs=n_gpus, join=True)

    if args.num_chunks == 1:
        merge_shards(args.model_key)

    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
