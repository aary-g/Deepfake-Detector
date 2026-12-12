"""CLI: assign each processed video to train, val or test.

Run after scripts/preprocess.py:
    python scripts/make_splits.py

Writes splits.csv next to metadata.csv.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepfake_detector.config import load_config  # noqa: E402
from deepfake_detector.data.splits import SPLITS, read_metadata, split_videos, write_splits  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Path to YAML config (default: configs/default.yaml)")
    parser.add_argument("--processed-dir", help="Override data.processed_dir")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    processed_dir = Path(args.processed_dir or data_cfg["processed_dir"])

    rows = read_metadata(processed_dir / "metadata.csv")
    if not rows:
        sys.exit(f"{processed_dir / 'metadata.csv'} lists no face crops, so there is nothing to split.")
    try:
        assignment = split_videos(
            rows, data_cfg["val_fraction"], data_cfg["test_fraction"], seed=cfg["train"]["seed"]
        )
    except ValueError as e:
        sys.exit(f"Could not split the dataset: {e}")
    write_splits(assignment, rows, processed_dir / "splits.csv")

    labels = {row["video_id"]: row["label"] for row in rows}
    counts = Counter((split, labels[video]) for video, split in assignment.items())
    for split in SPLITS:
        print(f"{split:<5} {counts[split, 0]} real, {counts[split, 1]} fake videos")
    print(f"Splits written to {processed_dir / 'splits.csv'}")


if __name__ == "__main__":
    main()
