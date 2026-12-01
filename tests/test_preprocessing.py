
import cv2
import numpy as np

from src.preprocessing import (
    ben_graham,
    blend_with_mask,
    resize_image
)


def create_test_image():
    """Create a synthetic RGB-like BGR image for testing."""
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    image[50:250, 50:350] = (120, 150, 180)
    return image


def test_ben_graham(tmp_path):
    image = create_test_image()

    image_path = tmp_path / "test_image.png"
    success, encoded = cv2.imencode(".png", image)
    assert success
    encoded.tofile(str(image_path))

    result = ben_graham(image_path)

    assert result is not None
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_blend_with_mask():
    original = create_test_image()
    enhanced = np.full_like(original, 200)

    result = blend_with_mask(
        original,
        enhanced,
        enhanced_weight=0.5
    )

    assert result is not None
    assert result.shape == original.shape
    assert result.dtype == np.uint8


def test_resize_image():
    image = create_test_image()

    result = resize_image(image, size=512)

    assert result.shape == (512, 512, 3)
    assert result.dtype == np.uint8
