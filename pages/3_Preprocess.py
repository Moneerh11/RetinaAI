
from pathlib import Path

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from ui_theme import apply_theme

st.set_page_config(
    page_title="RetinaAI - Preprocessing",
    page_icon="👁️",
    layout="wide",
)

apply_theme()


# =====================================================
# 1. Page Configuration
# =====================================================



PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

METADATA_PATH = DATA_DIR / "balanced_metadata.csv"


# =====================================================
# 2. Visual Theme
# =====================================================

st.markdown(
    """
    <style>
    :root {
        --burgundy: #762D43;
        --dusty-rose: #B97888;
        --light-pink: #F5E7EA;
        --off-white: #FCF9F7;
        --coral: #D98A82;
        --charcoal: #39343A;
    }

    .stApp {
        background-color: var(--off-white);
        color: var(--charcoal);
    }

    h1, h2, h3 {
        color: var(--burgundy) !important;
    }

    [data-testid="stMetric"] {
        background-color: #F5E7EA;
        border: 1px solid #E9D3D9;
        border-radius: 12px;
        padding: 16px;
    }

    [data-testid="stMetricLabel"] {
        color: #762D43 !important;
    }

    [data-testid="stMetricValue"] {
        color: #39343A !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E9D3D9;
        border-radius: 12px;
    }

    div.stButton > button {
        background-color: #762D43;
        color: white;
        border: none;
        border-radius: 8px;
    }

    div.stButton > button:hover {
        background-color: #B97888;
        color: white;
        border: none;
    }

    div[data-baseweb="select"] > div {
        border-radius: 8px;
    }

    hr {
        border-color: #E9D3D9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =====================================================
# 3. Load Metadata
# =====================================================

@st.cache_data
def load_data():

    if not METADATA_PATH.exists():
        return None

    df = pd.read_csv(METADATA_PATH)

    required_columns = [
        "image_id",
        "classe",
        "image_path",
        "processed_image_path",
        "is_augmented",
        "split",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    return df


# =====================================================
# 4. Resolve Image Paths
# =====================================================

def resolve_path(path):

    if pd.isna(path) or not str(path).strip():
        return None

    raw_path = str(path).strip()

    normalized_path = raw_path.replace("\\", "/")

    saved_path = Path(normalized_path)

    filename = saved_path.name

    candidates = []

    # Absolute path
    if saved_path.is_absolute():
        candidates.append(saved_path)

    # Relative to project root
    candidates.append(
        PROJECT_ROOT / saved_path
    )

    # Relative to data folder
    candidates.append(
        DATA_DIR / saved_path
    )

    # Common image locations
    candidates.extend([
        DATA_DIR / "Fundus_FDR26" / "images" / filename,
        DATA_DIR / "processed_images" / filename,
        DATA_DIR / "raw_images" / filename,
        DATA_DIR / "images" / filename,
        DATA_DIR / "balanced_augmented_images" / "train" / filename,
        DATA_DIR / "augmented_images" / "train" / filename,
    ])

    # Check possible locations
    for candidate in candidates:

        if candidate.exists() and candidate.is_file():
            return candidate

    # Search by filename inside data directory
    if DATA_DIR.exists():

        for candidate in DATA_DIR.rglob(filename):

            if candidate.is_file():
                return candidate

    return None


# =====================================================
# 5. Read Images Using PIL
# =====================================================

def read_image(path):

    actual_path = resolve_path(path)

    if actual_path is None:
        return None

    try:

        with Image.open(actual_path) as image:

            return image.convert("RGB").copy()

    except Exception:
        return None


# =====================================================
# 6. Page Header and Load Dataset
# =====================================================

st.title("Image Preprocessing")

st.markdown(
    """
    This page presents the preprocessing pipeline applied
    to retinal fundus images, including image enhancement,
    resizing, data splitting, and training data augmentation.
    """
)

st.divider()

try:

    df = load_data()

except Exception as error:

    st.error(f"Error loading metadata: {error}")
    st.stop()


if df is None:

    st.error(
        "balanced_metadata.csv was not found. "
        "Please run the preprocessing and augmentation pipeline first."
    )

    st.stop()


# =====================================================
# 7. Clean and Organize Metadata
# =====================================================

df["is_augmented"] = (
    df["is_augmented"]
    .astype(str)
    .str.strip()
    .str.lower()
    .isin(["true", "1", "yes"])
)

df["split"] = (
    df["split"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Separate original and augmented images
original = df[
    ~df["is_augmented"]
].copy()

augmented = df[
    df["is_augmented"]
].copy()

# Separate dataset splits
train = df[
    df["split"] == "train"
].copy()

validation = df[
    df["split"] == "validation"
].copy()

test = df[
    df["split"] == "test"
].copy()


# =====================================================
# 8. Dataset Overview
# =====================================================

st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Original Images",
    f"{len(original):,}"
)

col2.metric(
    "Augmented Images",
    f"{len(augmented):,}"
)

col3.metric(
    "Total Images",
    f"{len(df):,}"
)

col4.metric(
    "Image Size",
    "512 × 512"
)

st.caption(
    "Data augmentation was applied only to the training set. "
    "Validation and testing sets remained unchanged."
)

st.divider()


# =====================================================
# 9. Image Preprocessing
# =====================================================

st.header("2. Image Preprocessing")

st.markdown(
    """
    The following preprocessing techniques were applied:

    - **Ben Graham Preprocessing:** Enhances retinal details
      and reduces uneven illumination.
    - **Image Blending:** Combines the enhanced image with
      the original image to preserve useful visual information.
    - **Resizing:** Resizes images to 512 × 512 while
      preserving the original aspect ratio using black padding.
    """
)

st.subheader("Before and After Preprocessing")

st.markdown(
    "Select a disease grade and an image to compare its original "
    "and preprocessed versions."
)

# Grade selection
available_grades = sorted(
    df["classe"].dropna().unique().tolist()
)

if not available_grades:
    st.warning("No disease grades are available.")
    st.stop()

selected_grade = st.selectbox(
    "Select Disease Grade",
    options=available_grades,
    format_func=lambda grade: f"Grade {grade}",
)

# Get ALL images belonging to the selected grade
grade_images = (
    df[df["classe"] == selected_grade]
    .reset_index(drop=True)
)

st.caption(
    f"{len(grade_images):,} images available in Grade {selected_grade}."
)

if grade_images.empty:

    st.warning("No images are available for this grade.")

else:

    # Allow selection from all records in this grade
    selected_index = st.selectbox(
        "Choose an Image",
        options=list(range(len(grade_images))),
        format_func=lambda index: str(
    grade_images.iloc[index]["image_id"]
    ),
    )

    selected_row = grade_images.iloc[selected_index]

    st.caption(
        f"Image ID: {selected_row['image_id']} "
        f"| Dataset split: {selected_row['split'].title()}"
    )

    # Read selected original and processed images
    before_image = read_image(
        selected_row["image_path"]
    )

    after_image = read_image(
        selected_row["processed_image_path"]
    )

    col1, col2 = st.columns(2, gap="large")

    with col1:

        st.markdown("**Original Image**")

        if before_image is not None:

            st.image(
                before_image,
                use_container_width=True,
            )

        else:

            st.warning(
                "The original image could not be found or opened."
            )

    with col2:

        st.markdown("**Preprocessed Image**")

        if after_image is not None:

            st.image(
                after_image,
                use_container_width=True,
            )

        else:

            st.warning(
                "The preprocessed image could not be found or opened."
            )

st.divider()


# =====================================================
# 10. Dataset Splitting
# =====================================================

st.header("3. Dataset Splitting")

st.markdown(
    """
    The original dataset was divided into three subsets:

    - **Training:** Used to train the AI model.
    - **Validation:** Used to monitor model performance.
    - **Testing:** Used for final model evaluation.

    Data augmentation was applied only to training images.
    """
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Training",
    f"{len(train):,}"
)

col2.metric(
    "Validation",
    f"{len(validation):,}"
)

col3.metric(
    "Testing",
    f"{len(test):,}"
)

split_data = pd.DataFrame({
    "Dataset": [
        "Training",
        "Validation",
        "Testing",
    ],
    "Images": [
        len(train),
        len(validation),
        len(test),
    ],
})

fig, ax = plt.subplots(figsize=(8, 4))

ax.bar(
    split_data["Dataset"],
    split_data["Images"],
    color="#B97888",
)

ax.set_title("Dataset Split Distribution")
ax.set_ylabel("Number of Images")

st.pyplot(fig)
plt.close(fig)

st.divider()


# =====================================================
# 11. Training Class Distribution
# =====================================================

st.header("4. Training Class Distribution")

st.markdown(
    """
    The original training dataset had an imbalanced
    class distribution.

    Data augmentation was used to balance the five
    disease grades and reduce the effect of class-count imbalance.

    Validation and testing distributions were not modified.
    """
)

class_counts = (
    train["classe"]
    .value_counts()
    .sort_index()
)

class_distribution = pd.DataFrame({
    "Disease Grade": [
        f"Grade {grade}"
        for grade in class_counts.index
    ],
    "Number of Images": class_counts.values,
})

col1, col2 = st.columns([2, 1])

with col1:

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        class_distribution["Disease Grade"],
        class_distribution["Number of Images"],
        color="#B97888",
    )

    ax.set_title("Balanced Training Class Distribution")
    ax.set_xlabel("Disease Grade")
    ax.set_ylabel("Number of Images")

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.markdown("**Class Counts**")

    st.dataframe(
        class_distribution,
        hide_index=True,
        use_container_width=True,
    )

    if (
        len(class_counts) == 5
        and class_counts.nunique() == 1
    ):

        st.success(
            "All five training classes are balanced."
        )

    else:

        st.info(
            "Training classes are not equally distributed."
        )

st.divider()


# =====================================================
# 12. Validation and Testing Distribution
# =====================================================

st.header("5. Validation and Testing Distribution")

col1, col2 = st.columns(2)

with col1:

    st.subheader("Validation Set")

    validation_counts = (
        validation["classe"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(validation_counts)

    st.dataframe(
        validation_counts.rename("Images"),
        use_container_width=True,
    )

with col2:

    st.subheader("Testing Set")

    test_counts = (
        test["classe"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(test_counts)

    st.dataframe(
        test_counts.rename("Images"),
        use_container_width=True,
    )

st.caption(
    "The original class distributions of validation "
    "and testing sets are preserved."
)

st.divider()


# =====================================================
# 13. Data Augmentation
# =====================================================

st.header("6. Data Augmentation")

st.markdown(
    """
    Data augmentation was applied to training images
    to increase the number of samples and balance the classes.

    The applied transformations include:

    - Random rotation (±10 degrees).
    - Horizontal flipping.
    - Random contrast adjustment.
    - Random brightness adjustment.
    """
)

original_train_count = len(
    original[
        original["split"] == "train"
    ]
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Original Training Images",
    f"{original_train_count:,}"
)

col2.metric(
    "New Augmented Images",
    f"{len(augmented):,}"
)

col3.metric(
    "Final Training Images",
    f"{len(train):,}"
)

st.divider()


# =====================================================
# 14. Final Summary
# =====================================================

st.header("7. Preprocessing Summary")

summary = pd.DataFrame({
    "Stage": [
        "Original Dataset",
        "Augmented Images",
        "Final Dataset",
        "Training Set",
        "Validation Set",
        "Testing Set",
    ],

    "Number of Images": [
        len(original),
        len(augmented),
        len(df),
        len(train),
        len(validation),
        len(test),
    ],
})

st.dataframe(
    summary,
    hide_index=True,
    use_container_width=True,
)

st.success(
    "Preprocessing overview loaded successfully."
)
