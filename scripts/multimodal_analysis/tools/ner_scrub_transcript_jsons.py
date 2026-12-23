"""Redact personal information in per-video transcript JSON files."""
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

from common import privacy_ner  # noqa: E402


def main():
    # Load the selected transcript files and apply the shared privacy scrubber.
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_ids", nargs="+", required=True)
    parser.add_argument("--dir", default=str(config.DATA_DIR / "transcripts_regen"))
    args = parser.parse_args()

    in_dir = Path(args.dir)
    records = {}
    # Load only existing transcripts and report missing files.
    for video_id in args.video_ids:
        path = in_dir / f"{video_id}.json"
        if not path.exists():
            print(f"[skip] {path} doesn't exist")
            continue
        records[video_id] = (path, json.loads(path.read_text()))

    if not records:
        print("No input files found -- nothing to scrub")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else -1
    print(f"Loading NER model {config.PRIVACY_NER_MODEL_NAME} on {'GPU' if device == 0 else 'CPU'}...")
    tokenizer = AutoTokenizer.from_pretrained(config.PRIVACY_NER_MODEL_NAME, cache_dir=config.CACHE_DIR)
    model = AutoModelForTokenClassification.from_pretrained(config.PRIVACY_NER_MODEL_NAME, cache_dir=config.CACHE_DIR)
    ner_pipeline = pipeline("ner", model=model, tokenizer=tokenizer, aggregation_strategy="simple", device=device)

    n_ok = 0
    for video_id, (path, record) in records.items():
        texts = [seg["text"] for seg in record["segments"]]

        start = time.time()
        texts = privacy_ner.scrub_structured_pii(
            texts,
            min_phone_digits=config.PRIVACY_REGEX_MIN_PHONE_DIGITS,
            min_digit_run=config.PRIVACY_REGEX_MIN_DIGIT_RUN,
        )
        redacted = privacy_ner.redact_texts(
            texts, ner_pipeline,
            entity_types=config.PRIVACY_NER_ENTITY_TYPES,
            score_threshold=config.PRIVACY_NER_SCORE_THRESHOLD,
            window_max_chars=config.PRIVACY_NER_WINDOW_MAX_CHARS,
            batch_size=config.PRIVACY_NER_BATCH_SIZE,
        )

        n_changed = 0
        examples = []
        for seg, old, new in zip(record["segments"], [s["text"] for s in record["segments"]], redacted):
            if new != seg["text"]:
                n_changed += 1
                if len(examples) < 5:
                    examples.append((seg["text"], new))
            seg["text"] = new

        # Keep the original transcript and write a separate scrubbed copy.
        out_path = path.with_name(path.stem + "_scrubbed.json")
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        n_ok += 1
        print(f"\n=== {video_id}: redacted {n_changed}/{len(record['segments'])} segments "
              f"in {time.time() - start:.1f}s -> {out_path}")
        for old, new in examples:
            print(f"  - {old}\n  + {new}")

    print(f"\nDone: scrubbed {n_ok} transcripts in {in_dir}")
    sys.exit(0 if n_ok else 1)


if __name__ == "__main__":
    main()
