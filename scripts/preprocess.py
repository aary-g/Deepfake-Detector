"""CLI: build a face-crop dataset from raw videos.

Put videos in data/raw/real/ and data/raw/fake/, then run:
    python scripts/preprocess.py                    # uses configs/default.yaml
    python scripts/preprocess.py --detector haar    # no torch needed
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from deepfake_detector.config import load_config  # noqa: E402
from deepfake_detector.data import build_dataset, build_detector  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Path to YAML config (default: configs/default.yaml)")
    parser.add_argument("--raw-dir", help="Override data.raw_dir")
    parser.add_argument("--out-dir", help="Override data.processed_dir")
    parser.add_argument("--detector", choices=["mtcnn", "haar"], help="Override face.detector")
    parser.add_argument("--num-frames", type=int, help="Override data.frames_per_video")
    parser.add_argument("--device", default=None, help="Device for MTCNN, e.g. cpu or cuda")
    parser.add_argument("--overwrite", action="store_true", help="Re-process videos that already have crops")
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_cfg, face_cfg = cfg["data"], cfg["face"]

    detector_name = args.detector or face_cfg["detector"]
    kwargs = {}
    if detector_name == "mtcnn":
        kwargs = {"device": args.device, "min_confidence": face_cfg["min_confidence"]}
    detector = build_detector(detector_name, **kwargs)

    metadata = build_dataset(
        raw_dir=args.raw_dir or data_cfg["raw_dir"],
        processed_dir=args.out_dir or data_cfg["processed_dir"],
        detector=detector,
        num_frames=args.num_frames or data_cfg["frames_per_video"],
        image_size=data_cfg["image_size"],
        margin=face_cfg["margin"],
        overwrite=args.overwrite,
    )
    print(f"Metadata written to {metadata}")


if __name__ == "__main__":
    main()
