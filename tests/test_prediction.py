import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from PIL import Image

from predict import preprocess_image, predict_image


# =================================
# Test 1: Image Preprocessing
# =================================

def test_preprocessing():

    image = Image.new("RGB", (640, 480), "white")

    result = preprocess_image(image)

    assert result.shape == (224, 224, 3)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()

    print("PASS: Image preprocessing")


# =================================
# Test 2: Prediction
# =================================

class MockModel:

    def predict(self, image, verbose=0):

        assert image.shape == (1, 224, 224, 3)

        return np.array([
            [0.05, 0.10, 0.15, 0.20, 0.50]
        ])


def test_prediction():

    image = Image.new("RGB", (640, 480), "white")

    model = MockModel()

    result = predict_image(image, model)

    assert result["class"] == 4

    assert result["class_name"] == (
        "Proliferative Diabetic Retinopathy"
    )

    assert result["confidence"] == 0.50

    print("PASS: Prediction")


# =================================
# Run Tests
# =================================

if __name__ == "__main__":

    test_preprocessing()
    test_prediction()

    print("\nAll prediction tests passed!")