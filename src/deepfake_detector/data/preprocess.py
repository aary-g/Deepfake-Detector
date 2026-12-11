"""Turn raw videos into a dataset of face crops plus a metadata CSV.

Expected input layout:
    raw_dir/real/**/*.mp4
    raw_dir/fake/**/*.mp4

Output layout:
    processed_dir/faces/<label>/<video>/<frame>.jpg
    processed_dir/metadata.csv   (video_id, label, path)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
from tqdm import tqdm

from .face_detector import FaceDetector, crop_face, largest_face
from .video_utils import extract_frames

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LABELS = {"real": 0, "fake": 1}
METADATA_FIELDS = ["video_id", "label", "path"]


@dataclass(frozen=True)
class VideoItem:
    path: Path
    label_name: str
    video_id: str

    @property
    def label(self) -> int:
        return LABELS[self.label_name]


def discover_videos(raw_dir: str | Path) -> list[VideoItem]:
    """Find all videos under raw_dir/real and raw_dir/fake."""
    raw_dir = Path(raw_dir)
    items: list[VideoItem] = []
    for label_name in LABELS:
        label_dir = raw_dir / label_name
        if not label_dir.is_dir():
            continue
        for path in sorted(label_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                rel = path.relative_to(label_dir).with_suffix("").as_posix()
                items.append(VideoItem(path, label_name, f"{label_name}/{rel}"))
    return items


def process_video(
    video_path: str | Path,
    out_dir: str | Path,
    detector: FaceDetector,
    num_frames: int = 32,
    image_size: int = 224,
    margin: float = 0.3,
) -> list[Path]:
    """Sample frames, crop the largest face in each, and save crops as JPEGs.

    Frames with no detected face are skipped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for i, frame in enumerate(extract_frames(video_path, num_frames=num_frames)):
        face = largest_face(detector.detect(frame))
        if face is None:
            continue
        crop = crop_face(frame, face, margin=margin, size=image_size)
        path = out_dir / f"{i:04d}.jpg"
        cv2.imwrite(str(path), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        saved.append(path)
    return saved


def build_dataset(
    raw_dir: str | Path,
    processed_dir: str | Path,
    detector: FaceDetector,
    num_frames: int = 32,
    image_size: int = 224,
    margin: float = 0.3,
    overwrite: bool = False,
) -> Path:
    """Process every video in raw_dir and write processed_dir/metadata.csv.

    Videos that already have crops are reused unless `overwrite` is set,
    so an interrupted run can be resumed.
    """
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    items = discover_videos(raw_dir)
    if not items:
        raise FileNotFoundError(f"No videos found in {raw_dir / 'real'} or {raw_dir / 'fake'}")

    rows: list[dict] = []
    skipped = 0
    for item in tqdm(items, desc="Videos", unit="video"):
        out_dir = processed_dir / "faces" / item.video_id
        existing = sorted(out_dir.glob("*.jpg")) if out_dir.is_dir() else []
        if existing and not overwrite:
            crops = existing
        else:
            try:
                crops = process_video(item.path, out_dir, detector, num_frames, image_size, margin)
            except (OSError, ValueError) as e:
                tqdm.write(f"Skipping {item.path}: {e}")
                skipped += 1
                continue
        if not crops:
            skipped += 1
        rows.extend(
            {
                "video_id": item.video_id,
                "label": item.label,
                "path": crop.relative_to(processed_dir).as_posix(),
            }
            for crop in crops
        )

    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = processed_dir / "metadata.csv"
    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METADATA_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{len(items) - skipped}/{len(items)} videos produced face crops; {len(rows)} crops total.")
    return metadata_path
