"""Transcribe selected videos to individual JSON files."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

_STAGE1_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "01_transcribe_videos.py"


def load_stage1():
    # Reuse the main transcription implementation without duplicating its code.
    spec = importlib.util.spec_from_file_location("stage01_transcribe", _STAGE1_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    # Transcribe only the requested videos and write one JSON file per video.
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_ids", nargs="+", required=True)
    parser.add_argument("--language", default=None,
                        help="Force a Whisper language code (e.g. fi); default: auto-detect.")
    parser.add_argument("--out_dir", default=str(config.DATA_DIR / "transcripts_regen"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stage1 = load_stage1()

    n_ok, n_failed = 0, 0
    # Continue with the remaining IDs if one transcription fails.
    for video_id in args.video_ids:
        print(f"=== Transcribing {video_id} ===", flush=True)
        result = stage1.transcribe_video(video_id, language=args.language)
        if result["error"] is not None:
            n_failed += 1
            print(f"{video_id}: FAILED - {result['error']}", flush=True)
            continue
        del result["error"]
        out_path = out_dir / f"{video_id}.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        n_ok += 1
        print(
            f"{video_id}: {len(result['segments'])}/{result['n_segments_total']} segments kept "
            f"(lang={result['language']}, speech={result['audio_events']['speech']:.0%}) -> {out_path}",
            flush=True,
        )

    print(f"Done: {n_ok} transcribed, {n_failed} failed -> {out_dir}")
    # Return a nonzero status when any requested video failed.
    sys.exit(1 if n_failed else 0)


if __name__ == "__main__":
    main()
