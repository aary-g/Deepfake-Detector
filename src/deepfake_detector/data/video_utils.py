"""Video reading and frame sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoInfo:
    frame_count: int
    fps: float
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


def _open(path: str | Path) -> cv2.VideoCapture:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Could not open video: {path}")
    return cap


def get_video_info(path: str | Path) -> VideoInfo:
    """Return basic metadata for a video file."""
    cap = _open(path)
    try:
        return VideoInfo(
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def sample_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Pick up to `num_frames` indices spread uniformly across the video."""
    if total_frames <= 0 or num_frames <= 0:
        return []
    if num_frames >= total_frames:
        return list(range(total_frames))
    return np.linspace(0, total_frames - 1, num_frames).round().astype(int).tolist()


def extract_frames(path: str | Path, num_frames: int = 32, rgb: bool = True) -> list[np.ndarray]:
    """Extract `num_frames` uniformly sampled frames from a video.

    Frames are returned as HxWx3 uint8 arrays (RGB by default).
    Reads sequentially, which is more reliable than seeking for many codecs.
    """
    cap = _open(path)
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = set(sample_frame_indices(total, num_frames))
        frames: list[np.ndarray] = []
        idx = 0
        while wanted:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in wanted:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if rgb else frame)
                wanted.discard(idx)
            idx += 1
        return frames
    finally:
        cap.release()
