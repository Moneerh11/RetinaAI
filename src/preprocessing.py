
import cv2
import numpy as np
from pathlib import Path

def blend_images(original, enhanced, enhanced_weight=0.5):
    """
    Blend the original retinal image with its Ben Graham version.

    enhanced_weight controls how much of the enhanced image is used.
    """

    if original.shape != enhanced.shape:
        raise ValueError("Images must have the same dimensions.")

    if not 0 <= enhanced_weight <= 1:
        raise ValueError("enhanced_weight must be between 0 and 1.")

    blended = cv2.addWeighted(
        original,
        1 - enhanced_weight,
        enhanced,
        enhanced_weight,
        0
    )

    return blended


def ben_graham(image_path, sigma=10):
    """
    Apply Ben Graham preprocessing to a retinal image.

    Args:
        image_path: Path to the original image.
        sigma: Gaussian blur strength.

    Returns:
        Enhanced image in BGR format.
    """

    image_array = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=sigma
    )

    enhanced = cv2.addWeighted(
        image, 4,
        blurred, -4,
        128
    )

    return enhanced

def blend_with_mask(original, enhanced, enhanced_weight=0.5):
    """
    Blend original and enhanced retinal images
    while preserving the original black background.
    """

    if original.shape != enhanced.shape:
        raise ValueError("Images must have the same dimensions.")

    if not 0 <= enhanced_weight <= 1:
        raise ValueError("Weight must be between 0 and 1.")

    # Create a mask for the retinal area
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

    # Blend the original and enhanced images
    blended = cv2.addWeighted(
        original, 1 - enhanced_weight,
        enhanced, enhanced_weight,
        0
    )

    # Keep the original image outside the retinal area
    result = original.copy()
    result[mask > 0] = blended[mask > 0]

    return result


def resize_image(image, size=512):
    """
    Resize an image while preserving its aspect ratio.
    Black padding is added to obtain a square image.

    Args:
        image: Input image (BGR).
        size: Desired output width and height.

    Returns:
        Resized square image.
    """

    if image is None:
        raise ValueError("Input image is empty.")

    height, width = image.shape[:2]

    # Calculate scale while preserving aspect ratio
    scale = min(size / width, size / height)

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    # Resize the image
    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # Create a black square canvas
    output = np.zeros((size, size, 3), dtype=np.uint8)

    # Calculate padding to center the image
    x_offset = (size - new_width) // 2
    y_offset = (size - new_height) // 2

    # Place resized image in the center
    output[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return output
