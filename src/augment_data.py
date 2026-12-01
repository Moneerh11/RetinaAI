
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

OUTPUT_DIR = (
    PROJECT_ROOT / "data" / "balanced_augmented_images" / "train"
)

OUTPUT_CSV = PROJECT_ROOT / "data" / "balanced_metadata.csv"

TARGET_PER_CLASS = 1002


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

    angle = random.uniform(-10, 10)
    center = (width // 2, height // 2)

    matrix = cv2.getRotationMatrix2D(
        center, angle, 1.0
    )

    rotated = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    if random.random() < 0.5:
        rotated = cv2.flip(rotated, 1)

    alpha = random.uniform(0.95, 1.05)
    beta = random.uniform(-5, 5)

    augmented = cv2.convertScaleAbs(
        rotated,
        alpha=alpha,
        beta=beta
    )

    return augmented


# ==========================================
# 4. Load original split metadata
# ==========================================

df = pd.read_csv(INPUT_CSV)

train_df = df[df["split"] == "train"].copy()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("RETINAAI - BALANCED DATA AUGMENTATION")
print("=" * 50)

print("Original training images:", len(train_df))


# ==========================================
# 5. Calculate augmentation requirements
# ==========================================

class_counts = train_df["classe"].value_counts()

target_count = max(
    TARGET_PER_CLASS,
    int(class_counts.max())
)

print("\nTarget images per class:", target_count)

augmented_records = []

# ==========================================
# 6. Generate balanced augmented images
# ==========================================

for grade in sorted(train_df["classe"].unique()):

    grade_data = train_df[
        train_df["classe"] == grade
    ].reset_index(drop=True)

    original_count = len(grade_data)

    needed = target_count - original_count

    print(f"\nGrade {grade}")
    print("Original:", original_count)
    print("Additional images needed:", needed)

    for i in range(needed):

        # Distribute augmentations across original images
        row = grade_data.iloc[i % original_count]

        image_id = str(row["image_id"])

        input_path = PROJECT_ROOT / str(
            row["processed_image_path"]
        )

        try:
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

            augmented = augment_image(image)

            augmented_id = f"{image_id}_bal{i + 1:04d}"

            output_path = OUTPUT_DIR / f"{augmented_id}.png"

            success, encoded = cv2.imencode(
                ".png",
                augmented
            )

            if not success:
                raise ValueError("Could not encode image.")

            encoded.tofile(str(output_path))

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

    print(
        f"Successfully generated: {sum(
            1 for r in augmented_records
            if r['classe'] == grade
        )}"
    )


# ==========================================
# 7. Prepare balanced metadata
# ==========================================

original_records = df.copy()

original_records["original_image_id"] = original_records["image_id"]
original_records["is_augmented"] = False

augmented_df = pd.DataFrame(augmented_records)

balanced_df = pd.concat(
    [original_records, augmented_df],
    ignore_index=True
)

balanced_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# ==========================================
# 8. Final summary
# ==========================================

final_train = balanced_df[
    balanced_df["split"] == "train"
]

print("\n" + "=" * 50)
print("BALANCED AUGMENTATION SUMMARY")
print("=" * 50)

print("Original dataset:", len(df))
print("New augmented images:", len(augmented_df))
print("Final dataset:", len(balanced_df))

print("\nFinal split distribution:")
print(balanced_df["split"].value_counts())

print("\nBalanced training class distribution:")
print(
    final_train["classe"]
    .value_counts()
    .sort_index()
)

print("\nValidation class distribution:")
print(
    balanced_df[
        balanced_df["split"] == "validation"
    ]["classe"].value_counts().sort_index()
)

print("\nTesting class distribution:")
print(
    balanced_df[
        balanced_df["split"] == "test"
    ]["classe"].value_counts().sort_index()
)

print("\nFinal metadata saved to:", OUTPUT_CSV)
print("Augmented images saved to:", OUTPUT_DIR)

print("\nBalanced augmentation completed!")
