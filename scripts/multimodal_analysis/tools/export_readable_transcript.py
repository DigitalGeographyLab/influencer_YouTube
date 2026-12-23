"""Convert a transcript JSON record to readable text."""
import argparse
import json
import sys
from pathlib import Path


def main():
    # Convert timestamped segments into a readable transcript.
    parser = argparse.ArgumentParser()
    parser.add_argument("json_paths", nargs="+")
    args = parser.parse_args()

    # Write one plain-text transcript beside each input JSON file.
    for json_path_str in args.json_paths:
        json_path = Path(json_path_str)
        record = json.loads(json_path.read_text())
        out_path = json_path.with_suffix(".txt")
        text = " ".join(seg["text"] for seg in record["segments"])
        out_path.write_text(text, encoding="utf-8")
        print(f"{json_path.name} -> {out_path} "
              f"({len(record['segments'])} segments, {len(text)} chars, lang={record['language']})")

    sys.exit(0)


if __name__ == "__main__":
    main()
