import csv

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepfake_detector.data.dataset import FaceCropDataset, build_dataloaders  # noqa: E402
from deepfake_detector.data.splits import read_metadata, split_videos, write_splits  # noqa: E402
from deepfake_detector.data.transforms import RandomJPEG, build_eval_transform, build_train_transform  # noqa: E402


@pytest.fixture
def cfg(tmp_path):
    """An imbalanced dataset on disk: 4 real and 16 fake videos, 5 crops each."""
    rng = np.random.default_rng(0)
    rows = []
    for label, name, count in [(0, "real", 4), (1, "fake", 16)]:
        for v in range(count):
            folder = tmp_path / "faces" / name / str(v)
            folder.mkdir(parents=True)
            for c in range(5):
                cv2.imwrite(str(folder / f"{c}.jpg"), rng.integers(0, 255, (48, 48, 3), dtype=np.uint8))
                rows.append({"video_id": f"{name}/{v}", "label": label, "path": f"faces/{name}/{v}/{c}.jpg"})
    with (tmp_path / "metadata.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "label", "path"])
        writer.writeheader()
        writer.writerows(rows)
    write_splits(split_videos(rows), rows, tmp_path / "splits.csv")
    return {
        "data": {"processed_dir": str(tmp_path), "image_size": 32, "balance_classes": True},
        "train": {"batch_size": 8, "num_workers": 0, "seed": 42},
    }


def test_dataset_item(cfg):
    root = cfg["data"]["processed_dir"]
    rows = read_metadata(f"{root}/metadata.csv")
    dataset = FaceCropDataset(rows, root, build_eval_transform(32))
    image, label = dataset[0]
    assert image.shape == (3, 32, 32) and image.dtype == torch.float32
    assert label.item() == 0.0 and dataset[len(dataset) - 1][1].item() == 1.0


def test_only_train_transform_is_random():
    image = np.random.default_rng(0).integers(0, 255, (48, 48, 3), dtype=np.uint8)
    train, evaluate = build_train_transform(32), build_eval_transform(32)
    assert train(image).shape == (3, 32, 32)
    assert not torch.equal(train(image), train(image))
    assert torch.equal(evaluate(image), evaluate(image))


def test_random_jpeg_keeps_colours_and_shape():
    red = torch.zeros(3, 32, 40, dtype=torch.uint8)
    red[0] = 200
    out = RandomJPEG()(red)
    assert out.shape == red.shape and out.dtype == torch.uint8
    assert (out.int() - red.int()).abs().max() < 10


def test_train_loader_is_balanced(cfg):
    loader = build_dataloaders(cfg)["train"]
    assert np.mean(loader.dataset.labels) > 0.8
    drawn = torch.cat([labels for _ in range(20) for _, labels in loader])
    assert 0.4 < drawn.mean().item() < 0.6


def test_eval_loaders_keep_order(cfg):
    loaders = build_dataloaders(cfg)
    for split in ("val", "test"):
        labels = torch.cat([y for _, y in loaders[split]]).tolist()
        assert labels == loaders[split].dataset.labels


def test_loading_works_with_worker_processes(cfg):
    cfg["train"]["num_workers"] = 2
    images, labels = next(iter(build_dataloaders(cfg)["train"]))
    assert images.shape == (8, 3, 32, 32) and labels.shape == (8,)
