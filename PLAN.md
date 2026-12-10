# 7-Day Build Plan

| Day | Focus | Deliverables |
|-----|-------|--------------|
| 1 | Project setup & video I/O | Repo structure, README, requirements, config loader, frame extraction utility + CLI, unit tests |
| 2 | Face detection & preprocessing | MTCNN face detector, face cropping with margin, `preprocess.py` to build a face-crop dataset from raw videos |
| 3 | Dataset & data loading | PyTorch `Dataset`, split by video (no frame leakage), augmentations, class balancing |
| 4 | Model & training | EfficientNet-B0 classifier (`timm`), training loop, checkpointing, early stopping, logging |
| 5 | Evaluation & inference | AUC / F1 / confusion matrix, video-level score aggregation, `predict.py` CLI |
| 6 | Explainability & demo | Grad-CAM heatmaps, Gradio web app for uploading videos |
| 7 | Polish & release | GitHub Actions CI, Dockerfile, more tests, results in README, `v1.0.0` tag |

## Progress

- [x] Day 1 — Project setup & video I/O
- [ ] Day 2 — Face detection & preprocessing
- [ ] Day 3 — Dataset & data loading
- [ ] Day 4 — Model & training
- [ ] Day 5 — Evaluation & inference
- [ ] Day 6 — Explainability & demo
- [ ] Day 7 — Polish & release
