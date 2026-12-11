import numpy as np
import pytest

from deepfake_detector.data import FaceBox, HaarFaceDetector, build_detector, crop_face, largest_face, square_box


def test_square_box_is_square_and_centred():
    x1, y1, x2, y2 = square_box(FaceBox(40, 50, 60, 90), margin=0.5)
    assert x2 - x1 == y2 - y1 == 60          # longest side 40 * 1.5
    assert (x1 + x2) / 2 == 50 and (y1 + y2) / 2 == 70


def test_crop_face_resizes():
    image = np.random.randint(0, 255, (200, 300, 3), dtype=np.uint8)
    crop = crop_face(image, FaceBox(100, 50, 180, 150), margin=0.3, size=112)
    assert crop.shape == (112, 112, 3)
    assert crop.dtype == np.uint8


def test_crop_face_pads_at_image_border():
    image = np.full((100, 100, 3), 255, dtype=np.uint8)
    crop = crop_face(image, FaceBox(0, 0, 40, 40), margin=1.0, size=80)
    assert crop.shape == (80, 80, 3)
    assert crop[0, 0].sum() == 0              # top-left is zero padding
    assert crop[-1, -1].sum() == 255 * 3      # bottom-right is inside the image


def test_crop_face_rejects_empty_box():
    image = np.zeros((50, 50, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_face(image, FaceBox(10, 10, 10, 10))


def test_largest_face():
    small, big = FaceBox(0, 0, 10, 10), FaceBox(0, 0, 30, 20)
    assert largest_face([small, big]) is big
    assert largest_face([]) is None


def test_haar_detector_finds_nothing_in_blank_image():
    detector = HaarFaceDetector()
    assert detector.detect(np.zeros((120, 160, 3), dtype=np.uint8)) == []


def test_build_detector():
    assert isinstance(build_detector("haar"), HaarFaceDetector)
    with pytest.raises(ValueError):
        build_detector("nope")
