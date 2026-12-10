"""CLI: extract uniformly sampled frames from a video and save them as JPEGs.

Example:
    python scripts/extract_frames.py --video data/raw/real/sample.mp4 --out data/processed/sample --num-frames 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepfake_detector.data import extract_frames, get_video_info  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--out", required=True, help="Output directory for frames")
    parser.add_argument("--num-frames", type=int, default=32)
    args = parser.parse_args()

    info = get_video_info(args.video)
    print(f"Video: {info.width}x{info.height}, {info.fps:.2f} fps, {info.frame_count} frames ({info.duration:.1f}s)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = extract_frames(args.video, num_frames=args.num_frames, rgb=False)
    for i, frame in enumerate(frames):
        cv2.imwrite(str(out_dir / f"frame_{i:04d}.jpg"), frame)
    print(f"Saved {len(frames)} frames to {out_dir}")


if __name__ == "__main__":
    main()
