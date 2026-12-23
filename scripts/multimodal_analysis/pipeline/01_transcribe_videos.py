"""Transcribe influencer videos with Whisper and write timestamped segments."""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import whisper
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import allas_utils, config
from common.whisper_utils import SAMPLE_RATE, audio_event_summary, filter_hallucinated_segments, load_audio

_MODEL = None


def get_model():
    # Load Whisper once per worker process and reuse it for its assigned videos.
    global _MODEL
    if _MODEL is None:
        _MODEL = whisper.load_model(config.WHISPER_MODEL_NAME, download_root=config.CACHE_DIR)
    return _MODEL


def transcribe_video(video_id: str, language=None) -> dict:
    'Returns either {"video_id", "error": <message>} on failure, or the full transcript record (see module docstring) plus "error": None on success.'
    # Download, transcribe, filter, and summarize one video, then remove the local copy.
    conn = allas_utils.connect_to_allas()
    video_dir = config.DATA_DIR / "videos_tmp"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / f"{video_id}.mp4"

    if not allas_utils.download_object(conn, config.ALLAS_VIDEO_CONTAINER, f"{video_id}.mp4", str(video_path)):
        return {"video_id": video_id, "error": "download failed"}

    try:
        audio = load_audio(str(video_path))

        model = get_model()
        result = model.transcribe(audio, condition_on_previous_text=False, language=language)
        language = result["language"]

        raw_segments = [
            {
                "start": s["start"],
                "end": s["end"],
                "text": s["text"].strip(),
                "language": language,
                "no_speech_prob": s["no_speech_prob"],
                "avg_logprob": s["avg_logprob"],
                "compression_ratio": s["compression_ratio"],
            }
            for s in result["segments"]
        ]

        kept_segments, n_dropped = filter_hallucinated_segments(
            raw_segments,
            no_speech_prob_threshold=config.WHISPER_NO_SPEECH_PROB_THRESHOLD,
            avg_logprob_threshold=config.WHISPER_AVG_LOGPROB_THRESHOLD,
            compression_ratio_threshold=config.WHISPER_COMPRESSION_RATIO_THRESHOLD,
        )

        events = audio_event_summary(
            audio, SAMPLE_RATE, kept_segments,
            frame_seconds=config.AUDIO_EVENT_FRAME_SECONDS,
            silence_rms_threshold=config.AUDIO_EVENT_SILENCE_RMS_THRESHOLD,
        )

        return {
            "video_id": video_id,
            "language": language,
            "segments": kept_segments,
            "n_segments_total": len(raw_segments),
            "n_segments_dropped_hallucinated": n_dropped,
            "audio_events": events,
            "error": None,
        }
    except Exception as e:
        return {"video_id": video_id, "error": str(e)}
    finally:
        if video_path.exists():
            video_path.unlink()


def main():
    # Read the configured video table and transcribe each available video.
    df = pd.read_csv(config.VIDEOS_CSV)
    video_ids = df["video_id"].tolist()

    conn = allas_utils.connect_to_allas()
    available = allas_utils.list_container_video_ids(conn, config.ALLAS_VIDEO_CONTAINER)
    print(f"Transcribing {len(video_ids)} videos with timestamps")

    start = time.time()
    n_segments_kept_total = 0
    n_failed = 0
    config.TRANSCRIPTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as executor, open(config.TRANSCRIPTS_JSONL, "w") as out:
        # Transcribe concurrently and flush each completed record to JSONL.
        futures = {executor.submit(transcribe_video, vid): vid for vid in video_ids}
        with tqdm(total=len(futures), desc="Videos", unit="video") as pbar:
            for future in as_completed(futures):
                vid = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    result = {"video_id": vid, "error": str(e)}

                if result["error"] is not None:
                    n_failed += 1
                    tqdm.write(f"{result['video_id']}: FAILED - {result['error']}")
                else:
                    n_kept = len(result["segments"])
                    n_segments_kept_total += n_kept
                    tqdm.write(
                        f"{result['video_id']}: {n_kept}/{result['n_segments_total']} segments kept "
                        f"(lang={result['language']}, speech={result['audio_events']['speech']:.0%})"
                    )
                    del result["error"]
                    out.write(json.dumps(result) + "\n")
                    out.flush()

                pbar.set_postfix(segments=n_segments_kept_total, failed=n_failed)
                pbar.update(1)

    print(f"Done in {time.time() - start:.1f}s -- {n_segments_kept_total} segments kept total, {n_failed} videos failed")


if __name__ == "__main__":
    main()
