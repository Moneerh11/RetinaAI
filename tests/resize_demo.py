
from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import ben_graham, blend_with_mask, resize_image

df = pd.read_csv(PROJECT_ROOT / "data" / "cleaned_metadata.csv")

output_dir = PROJECT_ROOT / "data" / "grade_samples_512"
output_dir.mkdir(parents=True, exist_ok=True)

for grade in range(5):

    grade_data = df[df["classe"] == grade]
    selected_image = None

    for relative_path in grade_data["image_path"]:

        image_path = PROJECT_ROOT / relative_path

        if not image_path.exists():
            continue

        image_array = np.fromfile(str(image_path), dtype=np.uint8)
        original = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

        if original is not None:
            selected_image = image_path
            break

    if selected_image is None:
        print(f"Grade {grade}: No readable image!")
        continue

    enhanced = ben_graham(selected_image)

    processed = blend_with_mask(
        original,
        enhanced,
        enhanced_weight=0.5
    )

    resized = resize_image(processed, size=512)

    output_path = output_dir / f"grade_{grade}_processed.png"

    success, encoded = cv2.imencode(".png", resized)

    if not success:
        print(f"Grade {grade}: Encoding failed!")
        continue

    encoded.tofile(str(output_path))

    if not output_path.exists():
        print(f"Grade {grade}: Save failed!")
        continue

    print(f"Grade {grade}: SUCCESS")
    print(f"Original: {selected_image.name}")
    print(f"Processed: {output_path.name}")
    print(f"Shape: {resized.shape}")
    print(f"Size: {output_path.stat().st_size:,} bytes")
    print("-" * 40)

print("Five-grade 512 PNG test completed.")
