"""Image transforms for training and evaluation."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomJPEG(torch.nn.Module):
    """Re-encode a uint8 CxHxW image as JPEG at a random quality.

    Uses OpenCV because torchvision's JPEG transform is built on deprecated functions.
    """

    def __init__(self, quality: tuple[int, int] = (40, 95)):
        super().__init__()
        self.quality = quality

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        low, high = self.quality
        quality = int(torch.randint(low, high + 1, ()))
        bgr = np.ascontiguousarray(image.permute(1, 2, 0).numpy()[..., ::-1])
        ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)[..., ::-1]
        return torch.from_numpy(rgb.copy()).permute(2, 0, 1)


def _to_normalized_tensor() -> list:
    return [v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]


def build_train_transform(image_size: int = 224) -> v2.Compose:
    """Augmentations for training.

    Geometry and colour changes are mild. JPEG compression and blur imitate
    re-encoded social media videos, so the model does not rely on video quality.
    """
    return v2.Compose(
        [
            v2.ToImage(),
            v2.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.95, 1.05), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)], p=0.5),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.2),
            v2.RandomApply([RandomJPEG(quality=(40, 95))], p=0.5),
            *_to_normalized_tensor(),
        ]
    )


def build_eval_transform(image_size: int = 224) -> v2.Compose:
    """Deterministic transform for validation, testing and inference."""
    return v2.Compose(
        [v2.ToImage(), v2.Resize((image_size, image_size), antialias=True), *_to_normalized_tensor()]
    )
