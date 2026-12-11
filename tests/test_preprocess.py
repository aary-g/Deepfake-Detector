import csv

import pytest
from conftest import make_video

from deepfake_detector.data import FaceBox, build_dataset, discover_videos, process_video


class FixedBoxDetector:
    """Test double: returns one fixed face, or none on every `skip_every`-th call."""

    def __init__(self, skip_every: int = 0):
        self.calls = 0
        self.skip_every = skip_every

    def detect(self, image):
        self.calls += 1
        if self.skip_every and self.calls % self.skip_every == 0:
            return []
        return [FaceBox(16, 8, 48, 40)]


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    make_video(raw / "real" / "a.avi")
    make_video(raw / "fake" / "sub" / "b.avi")
    (raw / "real" / "notes.txt").write_text("not a video")
    return raw


def test_discover_videos(raw_dir):
    items = discover_videos(raw_dir)
    assert [(i.video_id, i.label) for i in items] == [("real/a", 0), ("fake/sub/b", 1)]


def test_process_video_skips_frames_without_faces(raw_dir, tmp_path):
    saved = process_video(
        raw_dir / "real" / "a.avi", tmp_path / "out", FixedBoxDetector(skip_every=2), num_frames=8, image_size=32
    )
    assert len(saved) == 4
    assert all(p.exists() for p in saved)


def test_build_dataset_writes_metadata(raw_dir, tmp_path):
    processed = tmp_path / "processed"
    metadata = build_dataset(raw_dir, processed, FixedBoxDetector(), num_frames=5, image_size=32)

    with metadata.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10
    assert {r["video_id"] for r in rows} == {"real/a", "fake/sub/b"}
    assert {r["label"] for r in rows if r["video_id"] == "fake/sub/b"} == {"1"}
    assert all((processed / r["path"]).exists() for r in rows)


def test_build_dataset_reuses_existing_crops(raw_dir, tmp_path):
    processed = tmp_path / "processed"
    build_dataset(raw_dir, processed, FixedBoxDetector(), num_frames=5, image_size=32)
    detector = FixedBoxDetector()
    build_dataset(raw_dir, processed, detector, num_frames=5, image_size=32)
    assert detector.calls == 0


def test_build_dataset_without_videos_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_dataset(tmp_path / "empty", tmp_path / "out", FixedBoxDetector())
