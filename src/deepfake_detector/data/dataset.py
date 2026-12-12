"""PyTorch dataset and data loaders for face crops.

Imported directly rather than from `deepfake_detector.data`, so preprocessing
keeps working without torch installed.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .splits import SPLITS, read_metadata, read_splits, select_split
from .transforms import build_eval_transform, build_train_transform


class FaceCropDataset(Dataset):
    """Face crops listed in metadata rows. Yields (image, label), label 1.0 = fake."""

    def __init__(self, rows: list[dict], root: str | Path, transform: Callable):
        self.rows = rows
        self.root = Path(root)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(row["label"], dtype=torch.float32)

    @property
    def labels(self) -> list[int]:
        return [row["label"] for row in self.rows]


def balanced_weights(labels: list[int]) -> list[float]:
    """Per-sample weights that make each class equally likely to be drawn."""
    counts = Counter(labels)
    return [1.0 / counts[label] for label in labels]


def build_dataloaders(cfg: dict[str, Any]) -> dict[str, DataLoader]:
    """Build train, val and test loaders from the project config.

    Only the training set is class-balanced and shuffled. Val and test keep their
    real class ratio and a fixed order, so predictions line up with `dataset.rows`.
    """
    data_cfg, train_cfg = cfg["data"], cfg["train"]
    root = Path(data_cfg["processed_dir"])
    rows = read_metadata(root / "metadata.csv")
    assignment = read_splits(root / "splits.csv")
    image_size = data_cfg["image_size"]
    num_workers = train_cfg["num_workers"]

    loaders: dict[str, DataLoader] = {}
    for split in SPLITS:
        is_train = split == "train"
        transform = build_train_transform(image_size) if is_train else build_eval_transform(image_size)
        dataset = FaceCropDataset(select_split(rows, assignment, split), root, transform)

        sampler = None
        generator = torch.Generator().manual_seed(train_cfg["seed"])
        if is_train and data_cfg["balance_classes"]:
            sampler = WeightedRandomSampler(
                balanced_weights(dataset.labels), num_samples=len(dataset), generator=generator
            )
        loaders[split] = DataLoader(
            dataset,
            batch_size=train_cfg["batch_size"],
            sampler=sampler,
            shuffle=is_train and sampler is None,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=num_workers > 0,
            generator=generator,
        )
    return loaders
