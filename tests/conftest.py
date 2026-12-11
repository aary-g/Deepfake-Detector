from pathlib import Path

import cv2
import numpy as np


def make_video(path: Path, num_frames: int = 30, size: tuple[int, int] = (64, 48)) -> Path:
    """Write a small MJPG video whose brightness encodes the frame index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (w, h))
    for i in range(num_frames):
        writer.write(np.full((h, w, 3), (i * 8) % 256, dtype=np.uint8))
    writer.release()
    return path
