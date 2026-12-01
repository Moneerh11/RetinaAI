"""EDA module: class distribution, sample images, size and brightness stats."""
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from PIL import Image

import numpy as np
import seaborn as sns

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ----------------------------------------------------------------------
# Function 1: class_distribution
# Bar chart of the number of images per DR grade
# ----------------------------------------------------------------------
def load_config():
    with open(PROJECT_ROOT / "config.json", encoding="utf-8") as f:
        return json.load(f)


def load_cleaned_data():
    """Read the cleaned metadata produced by data_loader.py."""
    config = load_config()
    csv_path = PROJECT_ROOT / config["output_path"]
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Run: python src/data_loader.py"
        )
    return pd.read_csv(csv_path)


def class_distribution(df):
    """Return (counts, figure) for the number of images per DR grade."""
    counts = df["classe"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    ax.bar_label(bars)
    ax.set_xlabel("DR grade (classe)")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution")
    logger.info("Class distribution: %s", counts.to_dict())
    return counts, fig


# ----------------------------------------------------------------------
# Function 2: sample_images
# Shows example fundus images for a chosen DR grade
# ----------------------------------------------------------------------
def sample_images(df, grade, n=4, seed=42):
    """Return a figure showing n random fundus images of the given grade."""
    subset = df[df["classe"] == grade]
    if subset.empty:
        raise ValueError(f"No images found for grade {grade}")
    subset = subset.sample(min(n, len(subset)), random_state=seed)

    fig, axes = plt.subplots(1, len(subset), figsize=(3.5 * len(subset), 3.5))
    if len(subset) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, subset.iterrows()):
        img_path = PROJECT_ROOT / row["image_path"]
        try:
            ax.imshow(Image.open(img_path))
        except (FileNotFoundError, OSError):
            logger.warning("Could not open image: %s", img_path)
            ax.text(0.5, 0.5, "Image not found", ha="center", va="center")
        ax.set_title(row["image_id"], fontsize=9)
        ax.axis("off")
    fig.suptitle(f"Grade {grade} examples")
    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------
# Function 3: compute_image_stats
# Width, height, brightness and contrast for a sample of images per grade
# ----------------------------------------------------------------------
def compute_image_stats(df, per_grade=50, seed=42):
    """Return a DataFrame with size and brightness stats (sampled per grade)."""
    sampled = pd.concat([
        g.sample(min(per_grade, len(g)), random_state=seed)
        for _, g in df.groupby("classe")
    ])
    rows = []
    for _, row in sampled.iterrows():
        img_path = PROJECT_ROOT / row["image_path"]
        try:
            with Image.open(img_path) as img:
                width, height = img.size
                gray = np.asarray(img.convert("L"), dtype=np.float32)
            rows.append({
                "image_id": row["image_id"],
                "classe": row["classe"],
                "width": width,
                "height": height,
                "brightness": gray.mean(),
                "contrast": gray.std(),
            })
        except (FileNotFoundError, OSError):
            logger.warning("Could not open image: %s", img_path)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Function 4: plot_image_stats
# Boxplots of brightness/contrast per grade + width vs height scatter
# ----------------------------------------------------------------------
def plot_image_stats(stats):
    """Return a figure summarising brightness, contrast and image size."""
    if stats.empty:
        raise ValueError("No image stats to plot")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.boxplot(data=stats, x="classe", y="brightness", ax=axes[0])
    axes[0].set_title("Brightness per grade")
    sns.boxplot(data=stats, x="classe", y="contrast", ax=axes[1])
    axes[1].set_title("Contrast per grade")
    sns.scatterplot(data=stats, x="width", y="height", hue="classe",
                    palette="viridis", ax=axes[2])
    axes[2].set_title("Image size (width x height)")
    fig.tight_layout()
    return fig