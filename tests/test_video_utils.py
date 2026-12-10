from pathlib import Path

import cv2
import numpy as np
import pytest

from deepfake_detector.data import extract_frames, get_video_info, sample_frame_indices


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """Write a tiny 30-frame video whose brightness encodes the frame index."""
    path = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def test_sample_frame_indices_uniform():
    idx = sample_frame_indices(100, 5)
    assert idx == [0, 25, 50, 74, 99]


def test_sample_frame_indices_edge_cases():
    assert sample_frame_indices(0, 5) == []
    assert sample_frame_indices(10, 0) == []
    assert sample_frame_indices(3, 10) == [0, 1, 2]


def test_get_video_info(synthetic_video):
    info = get_video_info(synthetic_video)
    assert (info.width, info.height) == (64, 48)
    assert info.frame_count == 30


def test_extract_frames(synthetic_video):
    frames = extract_frames(synthetic_video, num_frames=8)
    assert len(frames) == 8
    assert frames[0].shape == (48, 64, 3)
    # brightness should increase across sampled frames
    means = [f.mean() for f in frames]
    assert means == sorted(means)


def test_missing_video_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_frames(tmp_path / "nope.mp4")
