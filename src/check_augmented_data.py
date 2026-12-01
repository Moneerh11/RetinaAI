
import cv2
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_ROOT / "data" / "final_metadata.csv"
AUGMENTED_DIR = PROJECT_ROOT / "data" / "augmented_images" / "train"

df = pd.read_csv(CSV_PATH)

aug_df = df[df["is_augmented"] == True].copy()

missing = 0
unreadable = 0
wrong_size = 0
valid = 0

for _, row in aug_df.iterrows():

    path = PROJECT_ROOT / row["processed_image_path"]

    if not path.exists():
        missing += 1
        continue

    image = cv2.imdecode(
        __import__("numpy").fromfile(str(path), dtype="uint8"),
        cv2.IMREAD_COLOR
    )

    if image is None:
        unreadable += 1
        continue

    if image.shape != (512, 512, 3):
        wrong_size += 1
        continue

    valid += 1

print("=" * 45)
print("AUGMENTED DATA QUALITY CHECK")
print("=" * 45)

print("Augmented records:", len(aug_df))
print("Valid images:", valid)
print("Missing images:", missing)
print("Unreadable images:", unreadable)
print("Wrong dimensions:", wrong_size)

print("\nOriginal records:", len(df[df["is_augmented"] == False]))
print("Augmented records:", len(aug_df))
print("Final records:", len(df))

if (
    valid == len(aug_df)
    and missing == 0
    and unreadable == 0
    and wrong_size == 0
):
    print("\nALL AUGMENTATION CHECKS PASSED!")
else:
    print("\nISSUES FOUND - REVIEW REQUIRED.")

