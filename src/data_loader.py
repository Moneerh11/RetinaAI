from pathlib import Path
import pandas as pd
import logging
import json
from PIL import Image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
BASE_DIR = Path(__file__).resolve().parent.parent

with open(BASE_DIR / "config.json", "r", encoding="utf-8") as file:
    config = json.load(file)

# Dataset paths
METADATA_PATH = BASE_DIR / config["metadata_path"]
IMAGES_DIR = BASE_DIR / config["images_dir"]
OUTPUT_PATH = BASE_DIR / config["output_path"]
VALID_CLASSES = config["valid_classes"]


def load_data():
    """Load metadata and link records to retinal images."""

    try:
        df = pd.read_excel(METADATA_PATH)

        df["image_path"] = df["image_id"].apply(
            lambda image_id: str(IMAGES_DIR / f"{image_id}.jpg")
        )

        logger.info("Loaded %d records successfully.", len(df))

        return df

    except Exception as error:
        logger.error("Failed to load data: %s", error)
        raise

def check_image(image_path):
    """Check whether an image exists and can be decoded."""

    try:
        with Image.open(image_path) as img:
            img.load()
        return True

    except (OSError, ValueError) as error:
        logger.warning("Invalid image: %s - %s", image_path, error)
        return False


def validate_data(df):
    """Validate dataset records and image paths."""

    report = {
        "total_records": len(df),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_ids": int(df["image_id"].duplicated().sum()),
        "invalid_labels": int(
            (~df["classe"].isin(VALID_CLASSES)).sum()
        ),
        "missing_images": int(
            (~df["image_path"].apply(
                lambda p: Path(p).is_file()
            )).sum()
        ),
        "class_distribution": (
            df["classe"].value_counts().sort_index().to_dict()
        )
    }

    logger.info("Data validation completed.")

    return report

def clean_data(df):
    """Remove invalid records and unreadable images."""

    cleaned_df = df.copy()

    # Remove missing essential values
    cleaned_df = cleaned_df.dropna(
        subset=["image_id", "classe", "image_path"]
    )

    # Remove duplicate image IDs
    cleaned_df = cleaned_df.drop_duplicates(
        subset=["image_id"]
    )

    # Remove invalid class labels
    cleaned_df = cleaned_df[
        cleaned_df["classe"].isin(VALID_CLASSES)
    ]

    # Remove missing or unreadable images
    cleaned_df = cleaned_df[
        cleaned_df["image_path"].apply(check_image)
    ]

    cleaned_df = cleaned_df.reset_index(drop=True)

    logger.info(
        "Cleaning completed. Removed %d records.",
        len(df) - len(cleaned_df)
    )

    return cleaned_df

if __name__ == "__main__":
    df = load_data()
    report = validate_data(df)
    cleaned_df = clean_data(df)

    cleaned_df["image_path"] = cleaned_df["image_path"].apply(
        lambda p: Path(p).relative_to(BASE_DIR).as_posix()
    )

    output_path = OUTPUT_PATH
    cleaned_df.to_csv(output_path, index=False)

    print("Validation report:", report)
    print("Before cleaning:", len(df))
    print("After cleaning:", len(cleaned_df))
    print("Cleaned data saved to:", output_path)