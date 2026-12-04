
"""
Streamlit Evaluation & Explainability Page.
English-only interface displaying model performance metrics,
confusion matrix, interactive Grad-CAM heatmaps, and qualitative error analysis.
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ui_theme import apply_theme

apply_theme()

# ==========================================
# 1. Project Paths and Imports
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from predict import MODEL_PATH, load_trained_model
from src.evaluation import (
    DEFAULT_SPLIT_CSV,
    DR_CLASS_NAMES,
    RESULTS_DIR,
    evaluate_model_on_test_split,
)
from src.gradcam import create_gradcam_overlay


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ==========================================
# 2. Page Configuration
# ==========================================

st.set_page_config(
    page_title="RetinaAI - Model Evaluation",
    page_icon="📊",
    layout="wide",
)


# ==========================================
# 3. Visual Theme
# ==========================================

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
        background-color: var(--light-pink);
        border: 1px solid #E9D3D9;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--burgundy) !important;
    }

    [data-testid="stMetricValue"] {
        color: var(--charcoal) !important;
    }

    div.stButton > button {
        background-color: var(--burgundy);
        color: white;
        border: none;
        border-radius: 9px;
        padding: 0.55rem 1.5rem;
        font-weight: 600;
    }

    div.stButton > button:hover {
        background-color: var(--dusty-rose);
        color: white;
        border: none;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E9D3D9;
        border-radius: 12px;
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


# ==========================================
# 4. Class Explanations
# ==========================================

CLASS_EXPLANATIONS = {
    0: {
        "name": "No Diabetic Retinopathy (Class 0)",
        "desc": (
            "The heatmap shows no concentrated abnormal lesions; "
            "the model focused on normal retinal background "
            "and healthy blood vessels."
        ),
    },

    1: {
        "name": "Mild Diabetic Retinopathy (Class 1)",
        "desc": (
            "Highlighted warm regions (red/yellow) indicate small "
            "localized areas where early microaneurysms may be present."
        ),
    },

    2: {
        "name": "Moderate Diabetic Retinopathy (Class 2)",
        "desc": (
            "The model concentrated on multiple suspicious regions "
            "along retinal vessels showing moderate vascular changes "
            "or small hemorrhages."
        ),
    },

    3: {
        "name": "Severe Diabetic Retinopathy (Class 3)",
        "desc": (
            "Strong activation zones highlight widespread retinal "
            "abnormalities and blocked blood vessel regions requiring "
            "prompt specialist review."
        ),
    },

    4: {
        "name": "Proliferative Diabetic Retinopathy (Class 4)",
        "desc": (
            "Intense heatmap focus reflects advanced retinal changes "
            "and fragile abnormal vessel growth; urgent ophthalmologist "
            "evaluation is advised."
        ),
    },
}


# ==========================================
# 5. Page Header
# ==========================================

st.title("Model Evaluation & Grad-CAM Explainability")

st.markdown(
    """
    Quantitative performance evaluation of **EfficientNetB0**
    on the test set and visual explanation of predictions
    using **Grad-CAM** heatmaps.
    """
)

st.divider()


# ==========================================
# 6. Model Loading
# ==========================================

@st.cache_resource
def get_cached_model():
    """Load and cache the trained Keras model."""
    return load_trained_model()


# ==========================================
# 7. Load Saved Evaluation Results
# ==========================================

def load_saved_results():
    """Load precomputed evaluation artifacts from results/ if available."""

    summary_file = RESULTS_DIR / "evaluation_summary.json"
    cm_file = RESULTS_DIR / "confusion_matrix.png"
    cm_norm_file = RESULTS_DIR / "confusion_matrix_normalized.png"
    errors_file = RESULTS_DIR / "misclassified_samples.csv"

    if not summary_file.exists():
        return None

    with summary_file.open("r", encoding="utf-8") as f:
        metrics = json.load(f)

    errors_df = (
        pd.read_csv(errors_file)
        if errors_file.exists()
        else None
    )

    return {
        "metrics": metrics,
        "cm_path": cm_file if cm_file.exists() else None,
        "cm_norm_path": (
            cm_norm_file if cm_norm_file.exists() else None
        ),
        "errors_df": errors_df,
    }


# ==========================================
# 8. Performance Metrics & Confusion Matrix
# ==========================================

st.header("1. Performance Metrics & Confusion Matrix")

saved_data = load_saved_results()

if (
    saved_data is None
    and DEFAULT_SPLIT_CSV.exists()
    and MODEL_PATH.exists()
):

    if st.button(
        "▶️ Run Evaluation on Test Split",
        use_container_width=True,
    ):

        with st.spinner("Evaluating model on test images..."):

            try:

                evaluate_model_on_test_split(save_artifacts=True)

                saved_data = load_saved_results()

                st.success(
                    "Evaluation completed and saved successfully!"
                )

            except Exception as exc:

                logger.exception("Evaluation failed")

                st.error(
                    f"Error during evaluation: {exc}"
                )


if saved_data is not None:

    metrics = saved_data["metrics"]

    # --------------------------------------
    # Main Metrics
    # --------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Accuracy",
        f"{metrics['accuracy'] * 100:.2f}%",
    )

    col2.metric(
        "Macro F1-Score",
        f"{metrics['f1_macro']:.4f}",
    )

    col3.metric(
        "Weighted F1-Score",
        f"{metrics['f1_weighted']:.4f}",
    )

    col4.metric(
        "Test Samples",
        metrics.get("total_test_samples", "N/A"),
    )

    # --------------------------------------
    # Per-Class Classification Report
    # --------------------------------------

    st.subheader("Per-Class Classification Report")

    per_class = metrics.get("per_class_report", {})

    class_rows = []

    for class_id, class_label in DR_CLASS_NAMES.items():

        if class_label in per_class:

            row = per_class[class_label]

            class_rows.append(
                {
                    "Class": CLASS_EXPLANATIONS[class_id]["name"],
                    "Precision": round(row["precision"], 4),
                    "Recall": round(row["recall"], 4),
                    "F1-Score": round(row["f1-score"], 4),
                    "Support": int(row["support"]),
                }
            )

    if class_rows:

        st.dataframe(
            pd.DataFrame(class_rows),
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------
    # Confusion Matrix
    # --------------------------------------

    st.subheader("Confusion Matrix")

    normalize_cm = st.checkbox(
        "Show Normalized Confusion Matrix (%)",
        value=False,
    )

    selected_cm = (
        saved_data["cm_norm_path"]
        if normalize_cm
        else saved_data["cm_path"]
    )

    if selected_cm and selected_cm.exists():

        st.image(
            str(selected_cm),
            use_container_width=False,
            width=650,
        )

    else:

        st.info(
            "Confusion matrix image is not available yet."
        )

else:

    st.warning(
        "⚠️ Evaluation summary "
        "(`results/evaluation_summary.json`) is not generated yet. "
        "Run `py src/evaluation.py` locally after preparing "
        "`data/split_metadata.csv`."
    )


st.divider()


# ==========================================
# 9. Interactive Grad-CAM Explainability
# ==========================================

st.header("2. Visual Explainability (Grad-CAM Heatmap)")

st.markdown(
    """
    **Grad-CAM** highlights the retinal regions that influenced
    the CNN's decision most. Warm **red/yellow** zones indicate
    higher model attention.
    """
)

if not MODEL_PATH.exists():

    st.error(
        "❌ Trained model not found at "
        "`models/efficientnetb0_dr.keras`."
    )

else:

    uploaded_file = st.file_uploader(
        "Upload a retinal fundus image to generate Grad-CAM "
        "(PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
        key="gradcam_uploader",
    )

    alpha = st.slider(
        "Heatmap Overlay Opacity",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05,
    )

    if uploaded_file is not None:

        try:

            pil_image = Image.open(uploaded_file)

            pil_image.verify()

            uploaded_file.seek(0)

            pil_image = Image.open(uploaded_file).convert("RGB")

            if pil_image.width < 50 or pil_image.height < 50:

                st.warning(
                    "⚠️ Image dimensions are too small; "
                    "please upload a clear retinal image."
                )

            else:

                with st.spinner(
                    "Analyzing retinal image and generating Grad-CAM..."
                ):

                    model = get_cached_model()

                    gradcam_result = create_gradcam_overlay(
                        pil_image,
                        model,
                        alpha=alpha,
                    )

                pred_id = gradcam_result["predicted_class"]

                conf_pct = (
                    gradcam_result["confidence"] * 100
                )

                info = CLASS_EXPLANATIONS.get(
                    pred_id,
                    CLASS_EXPLANATIONS[0],
                )

                st.success(
                    f"**Predicted Severity:** {info['name']} "
                    f"| **Confidence:** {conf_pct:.2f}%"
                )

                # --------------------------------------
                # Grad-CAM Interpretation
                # --------------------------------------

                st.subheader("Model Interpretation")

                with st.container(border=True):

                    st.markdown(f"**{info['name']}**")

                    st.write(info["desc"])

                # --------------------------------------
                # Visual Results
                # --------------------------------------

                st.subheader("Visual Comparison")

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.image(
                        gradcam_result["original_rgb"],
                        caption="1. Original Image",
                        use_container_width=True,
                    )

                with c2:

                    st.image(
                        gradcam_result["preprocessed_rgb"],
                        caption="2. Ben Graham Preprocessed",
                        use_container_width=True,
                    )

                with c3:

                    st.image(
                        gradcam_result["overlay_rgb"],
                        caption="3. Grad-CAM Focus Overlay",
                        use_container_width=True,
                    )

        except (UnidentifiedImageError, OSError):

            st.error(
                "❌ Invalid or corrupted image file. "
                "Please upload a valid JPG or PNG image."
            )

        except Exception as exc:

            logger.exception("Grad-CAM generation error")

            st.error(
                f"❌ Failed to analyze image: {exc}"
            )


st.divider()


# ==========================================
# 10. Error Analysis & Limitations
# ==========================================

st.header("3. Qualitative Error Analysis & Limitations")

if (
    saved_data is not None
    and saved_data.get("errors_df") is not None
):

    errors_df = saved_data["errors_df"]

    st.markdown(
        f"Top **{len(errors_df)}** misclassified test cases "
        "(sorted by severity gap and confidence):"
    )

    st.dataframe(
        errors_df,
        use_container_width=True,
        hide_index=True,
    )


with st.expander(
    "📌 Key Error Patterns & System Limitations",
    expanded=True,
):

    st.markdown(
        """
        **Key Observations:**

        - **Adjacent Class Overlap:** Most misclassifications occur
          between neighboring severity grades (e.g., `Mild (1)` vs.
          `Moderate (2)`) due to subtle visual differences in early
          microvascular lesions.

        - **Class Imbalance:** The dataset has significantly more
          `No DR (0)` and `Moderate (2)` samples compared to
          `Severe (3)` and `Proliferative (4)` cases.

        - **Image Quality Sensitivity:** Variations in fundus camera
          lighting, blur, or lens opacity can reduce attention accuracy
          on fine vessels.

        - **Clinical Disclaimer:** This application is an AI screening
          aid and does not replace a certified ophthalmologist's diagnosis.
        """
    )
