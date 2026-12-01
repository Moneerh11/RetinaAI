
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import ben_graham, blend_with_mask

# Load cleaned metadata
csv_path = PROJECT_ROOT / "data" / "cleaned_metadata.csv"
df = pd.read_csv(csv_path)

# Select one readable image from each grade
for grade in range(5):

    grade_data = df[df["classe"] == grade]
    selected_image = None

    for relative_path in grade_data["image_path"]:
        image_path = PROJECT_ROOT / relative_path

        if image_path.exists():
            image_array = np.fromfile(
                str(image_path), dtype=np.uint8
            )
            original = cv2.imdecode(
                image_array, cv2.IMREAD_COLOR
            )

            if original is not None:
                selected_image = image_path
                break

    if selected_image is None:
        print(f"Grade {grade}: No readable image found!")
        continue

    # Apply Ben Graham
    enhanced = ben_graham(selected_image)

    # Blend 50% original + 50% enhanced,
    # preserving the original background
    final_image = blend_with_mask(
        original,
        enhanced,
        enhanced_weight=0.5
    )

    # Save the result
    output_path = (
        PROJECT_ROOT
        / "data"
        / "grade_samples"
        / f"grade_{grade}_processed.jpg"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    success, encoded = cv2.imencode(".jpg", final_image)

    if not success:
        print(f"Grade {grade}: Encoding failed!")
        continue

    encoded.tofile(str(output_path))

    print(f"Grade {grade}: SUCCESS")
    print(f"Original: {selected_image.name}")
    print(f"Processed: {output_path.name}")
    print(f"Shape: {final_image.shape}")
    print("-" * 40)

print("Five-grade preprocessing test completed.")
