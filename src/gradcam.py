"""
Grad-CAM explainability module for Diabetic Retinopathy Screening (Student 5 - Ghadah).
Generates class activation heatmaps and visual overlays for the trained EfficientNetB0 model.
"""

import logging
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import CLASS_NAMES, IMAGE_SIZE, MODEL_PATH, load_trained_model, preprocess_image

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _find_last_4d_layer_index(model: tf.keras.Model) -> int:
    """Find the index of the last spatial feature extractor layer (4D output)."""
    for idx in range(len(model.layers) - 1, -1, -1):
        layer = model.layers[idx]
        if isinstance(layer, tf.keras.layers.InputLayer):
            continue
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None and hasattr(layer, "output"):
            output_shape = tuple(layer.output.shape)
        if output_shape is not None and len(output_shape) == 4:
            return idx
    raise ValueError("No 4D spatial feature layer found in the model for Grad-CAM.")


def generate_gradcam_heatmap(
    preprocessed_image: np.ndarray,
    model: tf.keras.Model,
    class_index: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """
    Compute a normalized Grad-CAM heatmap (values in [0, 1]) for a preprocessed image.

    Args:
        preprocessed_image: Image array of shape (224, 224, 3).
        model: Loaded Keras classification model.
        class_index: Target class ID (defaults to model's top predicted class).

    Returns:
        Tuple of (heatmap_2d, predicted_class_index, confidence_score).
    """
    if preprocessed_image.ndim != 3:
        raise ValueError(f"Expected 3D image (H, W, C), got shape {preprocessed_image.shape}")

    img_tensor = tf.convert_to_tensor(
        np.expand_dims(preprocessed_image, axis=0), dtype=tf.float32
    )
    target_idx = _find_last_4d_layer_index(model)

    with tf.GradientTape() as tape:
        x = img_tensor
        for layer in model.layers[: target_idx + 1]:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            x = layer(x, training=False)

        conv_outputs = x
        tape.watch(conv_outputs)

        for layer in model.layers[target_idx + 1 :]:
            x = layer(x, training=False)

        predictions = x
        if class_index is None:
            class_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    if grads is None:
        raise RuntimeError("Failed to compute gradients for Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = conv_map @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    max_val = tf.math.reduce_max(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (max_val + 1e-8)

    confidence = float(predictions[0][class_index])
    logger.info(
        "Generated Grad-CAM for class %d (%s) with confidence %.2f%%",
        class_index,
        CLASS_NAMES.get(class_index, "Unknown"),
        confidence * 100,
    )
    return heatmap.numpy(), class_index, confidence


def create_gradcam_overlay(
    image: Image.Image,
    model: tf.keras.Model,
    alpha: float = 0.4,
    class_index: Optional[int] = None,
) -> dict:
    """
    Run full Grad-CAM pipeline on a PIL retinal image and return visual outputs.
    """
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL.Image.Image instance.")

    preprocessed = preprocess_image(image)
    heatmap, pred_class, confidence = generate_gradcam_heatmap(
        preprocessed, model, class_index=class_index
    )

    # Resize original image to match model input size for clean side-by-side display
    base_rgb = np.array(image.convert("RGB").resize(IMAGE_SIZE))

    heatmap_resized = cv2.resize(heatmap, IMAGE_SIZE)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    superimposed = cv2.addWeighted(base_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    return {
        "original_rgb": base_rgb,
        "preprocessed_rgb": np.uint8(np.clip(preprocessed, 0, 255)),
        "heatmap_rgb": heatmap_rgb,
        "overlay_rgb": superimposed,
        "predicted_class": pred_class,
        "class_name": CLASS_NAMES.get(pred_class, str(pred_class)),
        "confidence": confidence,
    }


if __name__ == "__main__":
    if MODEL_PATH.exists():
        loaded_model = load_trained_model()
        dummy_img = Image.new("RGB", (512, 512), color=(120, 60, 40))
        res = create_gradcam_overlay(loaded_model=loaded_model, image=dummy_img) if False else create_gradcam_overlay(dummy_img, loaded_model)
        print("Grad-CAM ran successfully! Predicted:", res["class_name"], f"({res['confidence']:.2%})")
    else:
        print(f"Model file not found at {MODEL_PATH}")