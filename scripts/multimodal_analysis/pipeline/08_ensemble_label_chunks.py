"""Label multimodal chunks with the configured LLM ensemble."""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, io_utils, llm_chat, rag_utils


SYSTEM_PROMPT_TEMPLATE = """
You are an expert annotator of nature-based tourism and outdoor recreation video content.
You are asked to label activities and experiences in a short excerpt from a video, using the candidate labels below.

You are given
- the video's title and description (textual content)
- a short excerpt from the video, including speech transcript (auditory content) and descriptions of what is visible in the excerpt (visual content)
- a list of possible labels: {taxonomy_desc}

Candidates:
{candidates}

Task:
- Choose the candidate labels that match this excerpt, and use the exact candidate names as given.
- For activity labeling, label only activities that the video creator actually performs in the excerpt. Do not label activities that are merely mentioned or performed by others.
- Use the video title and description only for context. Label what this excerpt actually shows or discusses.
- A chunk can have zero, one, or multiple labels.
- Return a valid JSON list of strings using the exact candidate names, e.g. ["Label A", "Label B"]. If none apply, return [].
- Output ONLY the JSON list, nothing else.

""".strip()

TAXONOMY_DESC = {
    "activities": "outdoor activities",
    "experiences": "nature experience types",
}


@dataclass
class PendingClassification:
    video_id: str
    chunk_index: int
    taxonomy_name: str
    messages: list[dict]
    candidate_labels: list[str]


def get_model_entry(model_key: str) -> dict:
    # Resolve the model family, size, and backend from its configured key.
    for entry in config.ENSEMBLE_MODELS:
        if entry["key"] == model_key:
            return entry
    raise ValueError(f"Unknown model_key {model_key!r}. Options: {[e['key'] for e in config.ENSEMBLE_MODELS]}")


def make_sbert_embed_fn(model: SentenceTransformer):
    def embed_fn(texts: list[str]):
        return model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
    return embed_fn


def load_retrievers(embed_fn) -> dict:
    # Load one RAG retriever for each taxonomy.
    retrievers = {}
    for name in config.TAXONOMIES:
        index_path = config.RAG_INDEX_DIR / f"{name}.pkl"
        index = rag_utils.TaxonomyIndex.load(index_path)
        retrievers[name] = rag_utils.TaxonomyRetriever(index, embed_fn)
    return retrievers


def _truncate(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "..."
    return text


def load_video_metadata() -> dict[str, dict]:
    'Reads VIDEOS_PKL\'s title/description columns once up front into a {video_id: {"title", "description"}} dict -- same rationale as 05_align_fuse_chunks.py\'s load_transcripts()/load_captions().'
    # Read titles and truncate descriptions before prompt construction.
    df = pd.read_csv(config.VIDEOS_CSV)[["video_id", "title", "description"]].fillna("")
    metadata = {}
    for row in df.itertuples(index=False):
        metadata[row.video_id] = {
            "title": row.title.strip(),
            "description": _truncate(row.description, config.VIDEO_DESCRIPTION_MAX_CHARS),
        }
    return metadata


def build_messages(
    chunk_text: str, taxonomy_name: str, candidates: list[tuple[str, str, float]],
    video_title: str, video_description: str,
) -> list[dict]:
    # Include video context and only the retrieved candidate labels in the prompt.
    candidate_block = "\n".join(f"- {label}: {definition}" for label, definition, _ in candidates)
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        taxonomy_desc=TAXONOMY_DESC[taxonomy_name], candidates=candidate_block
    )
    chunk_text = _truncate(chunk_text, config.CHUNK_TEXT_MAX_CHARS)
    user_content = (
        f"Video title: {video_title}\n"
        f"Video description: {video_description}\n\n"
        f"Video excerpt (the segment to classify):\n{chunk_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]


def load_fused_chunks(vlm_model_key: str) -> dict[str, list[dict]]:
    'Reads data/multimodal/fused_chunks_{vlm_model_key}.jsonl (one JSON object per video, written by 05_align_fuse_chunks.py) into a {video_id: chunks} dict, once up front -- same rationale as load_video_metadata() above.'
    # Index fused chunks by video ID for the selected caption model.
    path = config.DATA_DIR / f"fused_chunks_{vlm_model_key}.jsonl"
    if not path.exists():
        return {}
    fused_chunks = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            fused_chunks[payload["video_id"]] = payload["chunks"]
    return fused_chunks


def collect_pending(
    video_ids: list[str], retrievers: dict, video_metadata: dict, fused_chunks: dict[str, list[dict]],
) -> list[PendingClassification]:
    # Retrieve candidate labels and construct one prompt per chunk and taxonomy.
    pending = []
    for vid in video_ids:
        chunks = fused_chunks.get(vid)
        if not chunks:
            continue
        meta = video_metadata.get(vid, {"title": "", "description": ""})
        for chunk in chunks:
            for taxonomy_name, retriever in retrievers.items():
                candidates = retriever.retrieve(chunk["fused_text"], top_k=config.RAG_TOP_K)
                messages = build_messages(
                    chunk["fused_text"], taxonomy_name, candidates, meta["title"], meta["description"],
                )
                pending.append(PendingClassification(
                    video_id=vid,
                    chunk_index=chunk["chunk_index"],
                    taxonomy_name=taxonomy_name,
                    messages=messages,
                    candidate_labels=[c[0] for c in candidates],
                ))
    return pending


def merge_shards(model_key: str):
    "Concatenates every chunk's shard files (one per --chunk_index job) into the single CHUNK_LABELS_DIR/{taxonomy_name}/{model_key}.json stage 9 reads, and removes them."
    # Merge completed model shards into the files consumed by video aggregation.
    for taxonomy_name in config.TAXONOMIES:
        shard_dir = config.CHUNK_LABELS_DIR / taxonomy_name / model_key
        if not shard_dir.exists():
            continue
        shard_paths = sorted(shard_dir.glob("shard_*.json"))
        records = []
        for shard_path in shard_paths:
            records.extend(json.loads(shard_path.read_text()))
        merged_path = config.CHUNK_LABELS_DIR / taxonomy_name / f"{model_key}.json"
        with open(merged_path, "w") as f:
            json.dump(records, f)
        for shard_path in shard_paths:
            shard_path.unlink()
        shard_dir.rmdir()
        print(f"[{taxonomy_name}] merged {len(shard_paths)} shards ({len(records)} chunk predictions) -> {merged_path}")


def run(model_key: str, vlm_model_key: str, chunk_index: int, num_chunks: int, limit_videos: int | None = None):
    # Build prompts, call the selected backend, and write model-specific shards.
    from sentence_transformers import SentenceTransformer

    model_entry = get_model_entry(model_key)

    print(f"Loading RAG embedding model {config.RAG_EMBED_MODEL_NAME}...")
    sbert = SentenceTransformer(config.RAG_EMBED_MODEL_NAME, cache_folder=config.CACHE_DIR)
    embed_fn = make_sbert_embed_fn(sbert)
    retrievers = load_retrievers(embed_fn)

    video_metadata = load_video_metadata()
    fused_chunks = load_fused_chunks(vlm_model_key)
    df = pd.read_csv(config.VIDEOS_CSV)
    video_ids = df["video_id"].tolist()[chunk_index::num_chunks]
    if limit_videos is not None:
        video_ids = video_ids[:limit_videos]
    print(f"Building classification prompts for {len(video_ids)} videos (chunk {chunk_index}/{num_chunks})...")

    pending = collect_pending(video_ids, retrievers, video_metadata, fused_chunks)
    print(f"Classifying {len(pending)} (chunk, taxonomy) pairs with {model_key} ({model_entry['backend']})...")

    start = time.time()
    responses = llm_chat.chat_batch(
        [p.messages for p in pending], model_entry, max_tokens=config.ENSEMBLE_MAX_NEW_TOKENS,
    )

    results = {name: [] for name in config.TAXONOMIES}
    for p, response in zip(pending, responses):
        labels = io_utils.parse_label_list(response, p.candidate_labels)
        results[p.taxonomy_name].append({"video_id": p.video_id, "chunk_index": p.chunk_index, "labels": labels})

    for taxonomy_name, records in results.items():
        out_dir = config.CHUNK_LABELS_DIR / taxonomy_name / model_key
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"shard_{chunk_index}.json"
        with open(out_path, "w") as f:
            json.dump(records, f)
        print(f"[{taxonomy_name}] wrote {len(records)} chunk predictions -> {out_path}")

    if num_chunks == 1:
        merge_shards(model_key)

    print(f"Done in {time.time() - start:.1f}s")


def main():
    # Support both classification and merge-only execution.
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", required=True, choices=[e["key"] for e in config.ENSEMBLE_MODELS])
    parser.add_argument("--vlm_model_key", default=None, choices=[e["key"] for e in config.CAPTION_VLM_MODELS],
                         help="Which stage-5 fused_chunks_{vlm_model_key}.jsonl to classify -- "
                              "whichever stage-4 VLM you settled on (see 05_align_fuse_chunks.py). "
                              "Required unless --merge_only.")
    parser.add_argument("--chunk_index", type=int, default=0,
                         help="0-based index of this job's slice of videos (SLURM_ARRAY_TASK_ID); "
                              "this job only processes video_ids[chunk_index::num_chunks].")
    parser.add_argument("--num_chunks", type=int, default=1,
                         help="Total number of independent jobs video_ids is split across.")
    parser.add_argument("--merge_only", action="store_true",
                         help="Skip classification entirely; just merge every chunk's shard files "
                              "(run once after all --chunk_index jobs for this model finish).")
    parser.add_argument("--limit_videos", type=int, default=None,
                         help="Process at most this many videos from this job's slice, for a quick "
                              "smoke test. Not meant for production runs.")
    args = parser.parse_args()

    if args.merge_only:
        merge_shards(args.model_key)
        return

    if args.vlm_model_key is None:
        parser.error("--vlm_model_key is required unless --merge_only is set")

    run(args.model_key, args.vlm_model_key, args.chunk_index, args.num_chunks, limit_videos=args.limit_videos)


if __name__ == "__main__":
    main()
