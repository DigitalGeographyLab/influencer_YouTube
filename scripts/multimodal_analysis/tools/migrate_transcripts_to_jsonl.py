"""Migrate per-video transcript JSON files to JSONL."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

OLD_DIR = config.DATA_DIR / "transcripts_segmented"


def main():
    # Combine per-video transcript JSON files into one JSONL corpus.
    if not OLD_DIR.is_dir():
        print(f"Nothing to migrate: {OLD_DIR} doesn't exist")
        return

    # Process the legacy files in a stable order.
    paths = sorted(OLD_DIR.glob("*.json"))
    if not paths:
        print(f"Nothing to migrate: {OLD_DIR} has no .json files")
        return

    config.TRANSCRIPTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    n_written, n_failed = 0, 0
    with open(config.TRANSCRIPTS_JSONL, "w") as out:
        for path in paths:
            try:
                payload = json.loads(path.read_text())
            except Exception as e:
                print(f"[skip] {path.name}: {e}")
                n_failed += 1
                continue
            # Preserve each transcript record as one JSONL line.
            out.write(json.dumps(payload) + "\n")
            n_written += 1

    print(f"Wrote {n_written} transcripts to {config.TRANSCRIPTS_JSONL} ({n_failed} failed to parse)")
    print(f"Once you've confirmed this, it's safe to: rm -rf {OLD_DIR}")


if __name__ == "__main__":
    main()
