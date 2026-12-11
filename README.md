# Deepfake Video Detector

Detects manipulated (deepfake) videos by sampling frames, detecting faces, and classifying
each face crop with a CNN. The per-frame scores are then combined into one score for the whole video.

> 🚧 Work in progress. See [PLAN.md](PLAN.md) for the 7-day build roadmap.

## Pipeline

```
video ──► frame sampling ──► face detection ──► face crops ──► CNN (EfficientNet) ──► frame scores ──► video score
```

## Project structure

```
deepfake/
├── configs/            # YAML configs
├── data/
│   ├── raw/            # input videos: raw/real/*.mp4, raw/fake/*.mp4
│   └── processed/      # extracted frames / face crops
├── models/             # saved checkpoints
├── scripts/            # command-line entry points
├── src/deepfake_detector/
│   ├── config.py
│   └── data/
│       ├── video_utils.py      # frame sampling
│       ├── face_detector.py    # MTCNN / Haar face detection + cropping
│       └── preprocess.py       # videos -> face-crop dataset
└── tests/
```

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Extract frames from a video:

```bash
python scripts/extract_frames.py --video path/to/video.mp4 --out data/processed/video1 --num-frames 16
```

Build the face-crop dataset from `data/raw/real/` and `data/raw/fake/`:

```bash
python scripts/preprocess.py                    # MTCNN detector (needs torch + facenet-pytorch)
python scripts/preprocess.py --detector haar    # OpenCV Haar cascade, no torch required
```

This writes crops to `data/processed/faces/<real|fake>/<video>/NNNN.jpg` and an index at
`data/processed/metadata.csv` (`video_id, label, path`; label 0 = real, 1 = fake).
Videos that already have crops are skipped, so an interrupted run can be resumed; use `--overwrite` to redo them.

Run tests:

```bash
pytest
```

## Datasets

The project is designed to work with public deepfake datasets such as
[FaceForensics++](https://github.com/ondyari/FaceForensics),
[Celeb-DF](https://github.com/yuezunli/celeb-deepfakeforensics), and the
[DFDC](https://ai.meta.com/datasets/dfdc/) dataset. Place videos in `data/raw/real/` and `data/raw/fake/`.
