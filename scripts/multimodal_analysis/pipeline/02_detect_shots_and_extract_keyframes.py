"""Detect shots and extract and upload keyframes for one video."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
from scenedetect import AdaptiveDetector, SceneManager, open_video

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import allas_utils, config, keyframe_io
from common.shot_detection import build_tagged_segments, subsample_shots


def detect_shots(video_path: str) -> tuple[list[tuple[float, float]], float]:
    'Returns (shots, duration_seconds).'
    # Detect shot boundaries and use the full video as a fallback when none are found.
    video = open_video(video_path, backend="pyav")
    duration = video.duration.get_seconds() if video.duration is not None else 0.0

    scene_manager = SceneManager()
    scene_manager.add_detector(AdaptiveDetector(adaptive_threshold=config.SHOT_DETECTOR_ADAPTIVE_THRESHOLD))
    scene_manager.detect_scenes(video=video)

    shots = [(s.get_seconds(), e.get_seconds()) for s, e in scene_manager.get_scene_list()]
    shots = [(s, e) for s, e in shots if (e - s) >= config.MIN_SHOT_LEN_SECONDS]
    if not shots:
        shots = [(0.0, duration)]
    return shots, duration


class KeyframeExtractor:
    'Wraps a single pyav-backed VideoStream (same backend as detect_shots), reused across every extraction call in a run instead of opening the file once per keyframe.'

    def __init__(self, video_path: str):
        self.video = open_video(video_path, backend="pyav")

    def extract(self, timestamp_sec: float) -> bytes | None:
        'Returns encoded jpg bytes for the frame at timestamp_sec, or None if the seek/read failed.'
        # Seek to the requested timestamp and return JPEG bytes without writing a frame file.
        self.video.seek(timestamp_sec)
        frame = self.video.read()
        if frame is False:
            return None
        ok, buf = cv2.imencode(".jpg", frame)
        return buf.tobytes() if ok else None

    def close(self):
        self.video = None


def run(video_id: str, video_path: str, conn) -> int | None:
    'Returns the number of keyframes uploaded, or None if the Allas upload itself failed (distinct from 0, which means shot detection ran but found nothing to extract).'
    # Build tagged shot segments and encode keyframes in memory.
    raw_shots, duration = detect_shots(video_path)

    segments = build_tagged_segments(raw_shots, config.TARGET_KEYFRAME_INTERVAL_SECONDS)
    segments = subsample_shots(segments, config.MAX_KEYFRAMES_PER_VIDEO)

    shot_records = []
    frame_bytes = {}
    extractor = KeyframeExtractor(video_path)
    try:
        for i, (shot_index, start, end) in enumerate(segments):
            mid = (start + end) / 2.0
            frame_name = f"frame_{i:05d}_{mid:.2f}.jpg"
            data = extractor.extract(mid)
            if data is not None:
                frame_bytes[frame_name] = data
                shot_records.append({
                    "shot_index": shot_index, "start": start, "end": end,
                    "keyframe_ts": mid, "frame_name": frame_name,
                })
    finally:
        extractor.close()

    # Upload only when at least one keyframe was extracted.
    if shot_records:
        shard_bytes = keyframe_io.build_shard_bytes(video_id, shot_records, frame_bytes)
        if not keyframe_io.upload_shard(conn, video_id, shard_bytes):
            return None

    print(f"{video_id}: {len(shot_records)} keyframes (duration={duration:.1f}s, {len(segments)} segments, {len(raw_shots)} original shots)")
    return len(shot_records)


def main():
    # Process one video supplied by the SLURM array wrapper.
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_id")
    parser.add_argument("--video_path")
    args = parser.parse_args()

    if not (args.video_id and args.video_path):
        parser.error("--video_id and --video_path are required")

    conn = allas_utils.connect_to_allas()
    n_keyframes = run(args.video_id, args.video_path, conn)
    if n_keyframes is None:
        print(f"{args.video_id}: failed to upload keyframe shard to Allas", file=sys.stderr)
        sys.exit(1)
    if n_keyframes == 0:
        print(f"{args.video_id}: 0 keyframes extracted -- treating as failure", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
