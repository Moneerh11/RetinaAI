import numpy as np
import tensorflow as tf
import cv2

from pathlib import Path
from PIL import Image


# ==========================================
# 1. Model Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_ROOT / "models" / "efficientnetb0_dr.keras"

IMAGE_SIZE = (224, 224)

CLASS_NAMES = {
    0: "No Diabetic Retinopathy",
    1: "Mild Diabetic Retinopathy",
    2: "Moderate Diabetic Retinopathy",
    3: "Severe Diabetic Retinopathy",
    4: "Proliferative Diabetic Retinopathy"
}


# ==========================================
# 2. Load Trained Model
# ==========================================

def load_trained_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Please train the model first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    return model


# ==========================================
# 3. Preprocess Uploaded Image
# ==========================================

def preprocess_image(image):

    # Convert PIL image to RGB array
    image = image.convert("RGB")
    if image.width == 0 or image.height == 0:
        raise ValueError("Invalid image dimensions.")
    image_array = np.array(image)

    # Convert RGB to BGR to match training preprocessing
    original = cv2.cvtColor(
        image_array,
        cv2.COLOR_RGB2BGR
    )

    # Apply Ben Graham preprocessing
    blurred = cv2.GaussianBlur(
        original,
        (0, 0),
        sigmaX=10
    )

    enhanced = cv2.addWeighted(
        original,
        4,
        blurred,
        -4,
        128
    )

    # Create retinal area mask
    gray = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2GRAY
    )

    _, mask = cv2.threshold(
        gray,
        10,
        255,
        cv2.THRESH_BINARY
    )

    # Blend original and enhanced images
    blended = cv2.addWeighted(
        original,
        0.5,
        enhanced,
        0.5,
        0
    )

    # Preserve original black background
    processed = original.copy()
    processed[mask > 0] = blended[mask > 0]

    # Resize to 512 x 512 while preserving aspect ratio
    height, width = processed.shape[:2]

    scale = min(512 / width, 512 / height)

    new_width = int(round(width * scale))
    new_height = int(round(height * scale))

    resized = cv2.resize(
        processed,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    output = np.zeros(
        (512, 512, 3),
        dtype=np.uint8
    )

    x_offset = (512 - new_width) // 2
    y_offset = (512 - new_height) // 2

    output[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Convert BGR to RGB
    output = cv2.cvtColor(
        output,
        cv2.COLOR_BGR2RGB
    )

    # Resize to 224 x 224 as done during training
    output = tf.image.resize(
        output,
        IMAGE_SIZE
    ).numpy()

    return output


# ==========================================
# 4. Predict Image
# ==========================================

def predict_image(image, model):

    # Apply preprocessing
    image_array = preprocess_image(image)

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Predict
    predictions = model.predict(
        image_array,
        verbose=0
    )
    if predictions.shape != (1, len(CLASS_NAMES)):
        raise ValueError("Unexpected model output shape.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Model returned invalid predictions.")

    # Get predicted class
    predicted_class = int(
        np.argmax(predictions[0])
    )

    # Get confidence
    confidence = float(
        predictions[0][predicted_class]
    )
    confidence = float(
    np.clip(confidence, 0.0, 1.0)
    )

    return {
        "class": predicted_class,
        "class_name": CLASS_NAMES[predicted_class],
        "confidence": confidence
    }