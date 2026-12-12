"""Train/val/test splitting at the video level.

Crops from one video look almost identical, so splitting by crop would leak
training data into validation. Every crop of a video goes to the same split.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")
SPLIT_FIELDS = ["video_id", "label", "split"]


def read_metadata(path: str | Path) -> list[dict]:
    """Read metadata.csv into dicts with keys video_id, label (int) and path."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/preprocess.py first.")
    with path.open(newline="", encoding="utf-8") as f:
        return [{**row, "label": int(row["label"])} for row in csv.DictReader(f)]


def _holdout_sizes(n: int, val_fraction: float, test_fraction: float) -> tuple[int, int]:
    """Number of val and test videos, at least one for each requested split."""
    n_val = max(1, round(n * val_fraction)) if val_fraction > 0 else 0
    n_test = max(1, round(n * test_fraction)) if test_fraction > 0 else 0
    return n_val, n_test


def split_videos(
    rows: list[dict],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Map each video_id to 'train', 'val' or 'test', stratified by label."""
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and sum to less than 1")

    videos_by_label: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        videos_by_label[row["label"]].add(row["video_id"])

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for label in sorted(videos_by_label):
        videos = sorted(videos_by_label[label])
        n_val, n_test = _holdout_sizes(len(videos), val_fraction, test_fraction)
        if n_val + n_test >= len(videos):
            raise ValueError(
                f"Label {label} has only {len(videos)} video(s); "
                f"need at least {n_val + n_test + 1} to fill every split"
            )
        rng.shuffle(videos)
        for i, video in enumerate(videos):
            if i < n_val:
                assignment[video] = "val"
            elif i < n_val + n_test:
                assignment[video] = "test"
            else:
                assignment[video] = "train"
    return assignment


def write_splits(assignment: dict[str, str], rows: list[dict], path: str | Path) -> None:
    """Save the split so training and evaluation always use the same videos."""
    labels = {row["video_id"]: row["label"] for row in rows}
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_FIELDS)
        writer.writeheader()
        for video in sorted(assignment):
            writer.writerow({"video_id": video, "label": labels[video], "split": assignment[video]})


def read_splits(path: str | Path) -> dict[str, str]:
    """Read a splits.csv written by `write_splits`."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/make_splits.py first.")
    with path.open(newline="", encoding="utf-8") as f:
        return {row["video_id"]: row["split"] for row in csv.DictReader(f)}


def select_split(rows: list[dict], assignment: dict[str, str], split: str) -> list[dict]:
    """Return the crops belonging to one split."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Choose from {SPLITS}.")
    missing = {row["video_id"] for row in rows} - assignment.keys()
    if missing:
        raise ValueError(
            f"{len(missing)} video(s) have no split, e.g. '{min(missing)}'. Re-run scripts/make_splits.py."
        )
    return [row for row in rows if assignment[row["video_id"]] == split]
