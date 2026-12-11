"""Face detection backends and face cropping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceBox:
    """Axis-aligned face bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


def square_box(box: FaceBox, margin: float = 0.3) -> tuple[int, int, int, int]:
    """Return a square box centred on `box`, enlarged by `margin` (0.3 = 30%).

    The result may extend past the image border; `crop_face` pads as needed.
    """
    cx = (box.x1 + box.x2) / 2
    cy = (box.y1 + box.y2) / 2
    half = max(box.width, box.height) * (1 + margin) / 2
    return (
        int(round(cx - half)),
        int(round(cy - half)),
        int(round(cx + half)),
        int(round(cy + half)),
    )


def crop_face(image: np.ndarray, box: FaceBox, margin: float = 0.3, size: int = 224) -> np.ndarray:
    """Crop a square face region with margin and resize it to `size` x `size`.

    Regions outside the image are zero-padded so the face keeps its aspect ratio.
    """
    x1, y1, x2, y2 = square_box(box, margin)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Empty face box: {box}")

    h, w = image.shape[:2]
    pad_left, pad_top = max(0, -x1), max(0, -y1)
    pad_right, pad_bottom = max(0, x2 - w), max(0, y2 - h)
    if pad_left or pad_top or pad_right or pad_bottom:
        image = cv2.copyMakeBorder(
            image, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=0
        )
        x1, x2 = x1 + pad_left, x2 + pad_left
        y1, y2 = y1 + pad_top, y2 + pad_top

    crop = image[y1:y2, x1:x2]
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


def largest_face(faces: Iterable[FaceBox]) -> FaceBox | None:
    """Pick the largest face, which is usually the main subject of the video."""
    return max(faces, key=lambda f: f.area, default=None)


class FaceDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[FaceBox]:
        """Detect faces in an RGB uint8 image."""
        ...


class HaarFaceDetector:
    """Fast OpenCV Haar-cascade detector. No extra dependencies, lower accuracy."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5, min_size: int = 40):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)
        if self.cascade.empty():
            raise RuntimeError(f"Could not load Haar cascade from {path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        rects = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_size, self.min_size),
        )
        return [FaceBox(float(x), float(y), float(x + w), float(y + h)) for (x, y, w, h) in rects]


class MTCNNFaceDetector:
    """MTCNN detector from facenet-pytorch. Accurate; runs on GPU if available."""

    def __init__(self, device: str | None = None, min_confidence: float = 0.9):
        try:
            import torch
            from facenet_pytorch import MTCNN
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError(
                "The MTCNN backend needs torch and facenet-pytorch: pip install -r requirements.txt"
            ) from e

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.mtcnn = MTCNN(keep_all=True, device=device, post_process=False)
        self.min_confidence = min_confidence

    def detect(self, image: np.ndarray) -> list[FaceBox]:
        boxes, probs = self.mtcnn.detect(image)
        if boxes is None:
            return []
        return [
            FaceBox(*map(float, b), score=float(p))
            for b, p in zip(boxes, probs)
            if p is not None and p >= self.min_confidence
        ]


def build_detector(name: str = "mtcnn", **kwargs) -> FaceDetector:
    """Create a face detector by name: 'mtcnn' or 'haar'."""
    name = name.lower()
    if name == "mtcnn":
        return MTCNNFaceDetector(**kwargs)
    if name == "haar":
        return HaarFaceDetector(**kwargs)
    raise ValueError(f"Unknown face detector '{name}'. Choose 'mtcnn' or 'haar'.")
