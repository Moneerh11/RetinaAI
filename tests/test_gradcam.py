"""
Unit tests for src/gradcam.py (Student 5 - Ghadah).
"""

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from src.gradcam import create_gradcam_overlay, generate_gradcam_heatmap


def _build_dummy_cnn() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(4, (3, 3), activation="relu")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(5, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


def test_generate_gradcam_heatmap_shape_and_range():
    dummy_model = _build_dummy_cnn()
    dummy_img = np.random.rand(224, 224, 3).astype(np.float32) * 255.0

    heatmap, pred_class, confidence = generate_gradcam_heatmap(dummy_img, dummy_model)

    assert heatmap.ndim == 2
    assert np.min(heatmap) >= 0.0
    assert np.max(heatmap) <= 1.0
    assert 0 <= pred_class < 5
    assert 0.0 <= confidence <= 1.0


def test_gradcam_invalid_inputs():
    dummy_model = _build_dummy_cnn()

    with pytest.raises(ValueError):
        generate_gradcam_heatmap(np.zeros((224, 224)), dummy_model)

    with pytest.raises(TypeError):
        create_gradcam_overlay("not_a_pil_image", dummy_model)