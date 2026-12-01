
import cv2
import numpy as np
import pandas as pd
import random
from pathlib import Path


# ==========================================
# 1. Project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_CSV = PROJECT_ROOT / "data" / "split_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "augmented_images" / "train"

OUTPUT_CSV = PROJECT_ROOT / "data" / "final_metadata.csv"


# ==========================================
# 2. Reproducibility
# ==========================================

random.seed(42)
np.random.seed(42)


# ==========================================
# 3. Augmentation function
# ==========================================

def augment_image(image):

    height, width = image.shape[:2]

    # Random rotation: -10 to +10 degrees
    angle = random.uniform(-10, 10)

    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(
        center,
        angle,
        1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # Random horizontal flip
    if random.random() < 0.5:
        rotated = cv2.flip(rotated, 1)

    # Slight brightness and contrast changes
    alpha = random.uniform(0.95, 1.05)
    beta = random.uniform(-5, 5)

    augmented = cv2.convertScaleAbs(
        rotated,
        alpha=alpha,
        beta=beta
    )

    return augmented


# ==========================================
# 4. Load split metadata
# ==========================================

df = pd.read_csv(INPUT_CSV)

train_df = df[df["split"] == "train"].copy()

print("=" * 50)
print("RETINAAI - DATA AUGMENTATION")
print("=" * 50)

print("Training images:", len(train_df))

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 5. Generate augmented images
# ==========================================

augmented_records = []

for index, row in train_df.iterrows():

    image_id = str(row["image_id"])

    input_path = PROJECT_ROOT / row["processed_image_path"]

    try:
        # Read processed image
        image_array = np.fromfile(
            str(input_path),
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Could not read image.")

        # Apply augmentation
        augmented = augment_image(image)

        # Save augmented image
        augmented_id = f"{image_id}_aug1"

        output_path = OUTPUT_DIR / f"{augmented_id}.png"

        success, encoded = cv2.imencode(
            ".png",
            augmented
        )

        if not success:
            raise ValueError("Could not encode augmented image.")

        encoded.tofile(str(output_path))

        # Create metadata record
        record = row.to_dict()

        record["original_image_id"] = image_id
        record["image_id"] = augmented_id
        record["processed_image_path"] = str(
            output_path.relative_to(PROJECT_ROOT)
        )
        record["is_augmented"] = True

        augmented_records.append(record)

    except Exception as error:
        print(f"Error processing {image_id}: {error}")

    if (len(augmented_records)) % 500 == 0 and augmented_records:
        print(f"Augmented images: {len(augmented_records)}")


# ==========================================
# 6. Prepare final metadata
# ==========================================

original_records = df.copy()

original_records["original_image_id"] = original_records["image_id"]
original_records["is_augmented"] = False

augmented_df = pd.DataFrame(augmented_records)

final_df = pd.concat(
    [original_records, augmented_df],
    ignore_index=True
)

final_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ==========================================
# 7. Final summary
# ==========================================

print("\n" + "=" * 50)
print("AUGMENTATION SUMMARY")
print("=" * 50)

print("Original dataset:", len(df))
print("Original training images:", len(train_df))
print("Successfully augmented:", len(augmented_df))

print("\nFinal dataset distribution:")
print(final_df["split"].value_counts())

print("\nTraining class distribution:")
print(
    final_df[final_df["split"] == "train"]["classe"]
    .value_counts()
    .sort_index()
)

print("\nFinal metadata saved to:", OUTPUT_CSV)
print("Augmented images saved to:", OUTPUT_DIR)

print("\nAugmentation completed!")
