
import cv2
import numpy as np
import pandas as pd
from pathlib import Path


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATH = PROJECT_ROOT / "data" / "processed_metadata.csv"
IMAGE_DIR = PROJECT_ROOT / "data" / "processed_images"


# ==========================================
# 2. Load metadata
# ==========================================

df = pd.read_csv(METADATA_PATH)

print("=" * 50)
print("RETINAAI - DATASET QUALITY CHECK")
print("=" * 50)

print("\nTotal metadata records:", len(df))


# ==========================================
# 3. Check image files
# ==========================================

missing_images = []
unreadable_images = []
wrong_dimensions = []
wrong_channels = []

valid_images = 0

for index, row in df.iterrows():

    image_id = str(row["image_id"])
    image_path = PROJECT_ROOT / row["processed_image_path"]

    if not image_path.exists():
        missing_images.append(image_id)
        continue

    try:
        image_array = np.fromfile(
            str(image_path),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            unreadable_images.append(image_id)
            continue

        height, width = image.shape[:2]
        channels = image.shape[2]

        if (height, width) != (512, 512):
            wrong_dimensions.append(image_id)

        if channels != 3:
            wrong_channels.append(image_id)

        if (height, width) == (512, 512) and channels == 3:
            valid_images += 1

    except Exception as error:
        unreadable_images.append(image_id)

    if (index + 1) % 500 == 0 or index + 1 == len(df):
        print(f"Checked: {index + 1}/{len(df)}")


# ==========================================
# 4. Check metadata
# ==========================================

duplicate_ids = df["image_id"].duplicated().sum()

class_distribution = (
    df["classe"].value_counts().sort_index()
)


# ==========================================
# 5. Final report
# ==========================================

print("\n" + "=" * 50)
print("QUALITY CHECK RESULTS")
print("=" * 50)

print("Total records:", len(df))
print("Valid images:", valid_images)
print("Missing images:", len(missing_images))
print("Unreadable images:", len(unreadable_images))
print("Wrong dimensions:", len(wrong_dimensions))
print("Wrong channels:", len(wrong_channels))
print("Duplicate image IDs:", duplicate_ids)

print("\nClass distribution:")
print(class_distribution.to_string())

print("\nFinal status:")

if (
    valid_images == len(df)
    and not missing_images
    and not unreadable_images
    and not wrong_dimensions
    and not wrong_channels
    and duplicate_ids == 0
):
    print("ALL CHECKS PASSED!")

else:
    print("SOME ISSUES WERE FOUND. REVIEW THE RESULTS.")

print("\nQuality check completed!")

