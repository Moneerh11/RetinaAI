
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

from preprocessing import ben_graham, blend_with_mask, resize_image


# ==========================================
# 1. Define project paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

METADATA_PATH = PROJECT_ROOT / "data" / "cleaned_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed_images"

OUTPUT_CSV = PROJECT_ROOT / "data" / "processed_metadata.csv"

ERRORS_CSV = PROJECT_ROOT / "data" / "preprocessing_errors.csv"


# ==========================================
# 2. Load metadata
# ==========================================

df = pd.read_csv(METADATA_PATH)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("RETINAAI - IMAGE PREPROCESSING")
print("=" * 50)

print(f"Total images: {len(df)}")
print("Image size: 512 x 512")
print("Format: PNG")


# ==========================================
# 3. Process images
# ==========================================

processed_records = []
errors = []

for index, row in df.iterrows():

    image_id = str(row["image_id"])

    try:
        # Get original image path
        original_path = PROJECT_ROOT / row["image_path"]

        # Apply Ben Graham preprocessing
        enhanced = ben_graham(original_path)

        # Read original image for blending
        image_array = np.fromfile(
            str(original_path),
            dtype=np.uint8
        )

        original = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if original is None:
            raise ValueError("Could not read original image.")

        # Blend original and enhanced images
        blended = blend_with_mask(
            original,
            enhanced,
            enhanced_weight=0.5
        )

        # Resize image to 512 x 512
        processed = resize_image(
            blended,
            size=512
        )

        # Save as PNG
        output_path = OUTPUT_DIR / f"{image_id}.png"

        success, encoded = cv2.imencode(
            ".png",
            processed
        )

        if not success:
            raise ValueError("Could not encode image as PNG.")

        encoded.tofile(str(output_path))

        if not output_path.exists():
            raise ValueError("Image was not saved.")

        # Store metadata
        record = row.to_dict()
        record["processed_image_path"] = str(
            output_path.relative_to(PROJECT_ROOT)
        )

        processed_records.append(record)

    except Exception as error:

        errors.append({
            "image_id": image_id,
            "error": str(error)
        })

    # Display progress every 100 images
    if (index + 1) % 100 == 0 or index + 1 == len(df):
        print(
            f"Processed: {index + 1}/{len(df)}"
        )


# ==========================================
# 4. Export processed metadata
# ==========================================

processed_df = pd.DataFrame(processed_records)

processed_df.to_csv(
    OUTPUT_CSV,
    index=False
)

# Save errors if any
if errors:
    pd.DataFrame(errors).to_csv(
        ERRORS_CSV,
        index=False
    )


# ==========================================
# 5. Print final summary
# ==========================================

print("\n" + "=" * 50)
print("PREPROCESSING SUMMARY")
print("=" * 50)

print(f"Original images: {len(df)}")
print(f"Successfully processed: {len(processed_records)}")
print(f"Failed images: {len(errors)}")

print(f"\nProcessed images folder: {OUTPUT_DIR}")
print(f"Processed metadata: {OUTPUT_CSV}")

if errors:
    print(f"Error report: {ERRORS_CSV}")

print("\nPreprocessing completed!")
