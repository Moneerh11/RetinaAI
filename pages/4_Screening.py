
import streamlit as st
from PIL import Image
from pathlib import Path

from predict import load_trained_model, predict_image
from ui_theme import apply_theme

apply_theme()


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="RetinaAI - Screening",
    page_icon="👁️",
    layout="wide"
)


# ==========================================
# 2. Visual Theme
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
    unsafe_allow_html=True
)


# ==========================================
# 3. Model Configuration
# ==========================================

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "efficientnetb0_dr.keras"
)


@st.cache_resource
def get_model():
    return load_trained_model()


# ==========================================
# 4. Medical Advice
# ==========================================

ADVICE = {
    0: (
        "No signs of diabetic retinopathy were detected "
        "by the AI model. Continue regular diabetic eye examinations."
    ),

    1: (
        "The result suggests mild diabetic retinopathy. "
        "Consult an eye specialist for evaluation and follow-up."
    ),

    2: (
        "The result suggests moderate diabetic retinopathy. "
        "Please arrange an eye specialist examination."
    ),

    3: (
        "The result suggests severe diabetic retinopathy. "
        "Please seek prompt evaluation by an eye specialist."
    ),

    4: (
        "The result suggests proliferative diabetic retinopathy. "
        "Please seek prompt evaluation by an ophthalmologist."
    )
}


# ==========================================
# 5. Page Header
# ==========================================

st.title("Diabetic Retinopathy Screening")

st.markdown(
    """
    Upload a retinal fundus image to screen for diabetic
    retinopathy using the trained EfficientNetB0 model.

    The model classifies retinal images into five severity grades.
    """
)

st.divider()


# ==========================================
# 6. Image Upload
# ==========================================

st.subheader("Upload Retinal Image")

st.caption(
    "Supported formats: JPG, JPEG, and PNG."
)

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 7. Display Image
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.markdown("### Image Preview")

        preview_col1, preview_col2, preview_col3 = st.columns(
            [1, 2, 1]
        )

        with preview_col2:

            st.image(
                image,
                caption="Uploaded Retinal Image",
                use_container_width=True
            )

        st.divider()

        # ======================================
        # 8. Screening Button
        # ======================================

        if st.button(
            "Start Screening",
            use_container_width=True
        ):

            if not MODEL_PATH.exists():

                st.warning(
                    "The AI model is not available. "
                    "Please check the model file."
                )

            else:

                try:

                    with st.spinner(
                        "Analyzing retinal image..."
                    ):

                        model = get_model()

                        result = predict_image(image, model)

                    st.success("Screening completed!")

                    # ======================================
                    # 9. Screening Results
                    # ======================================

                    st.header("Screening Results")

                    result_col1, result_col2 = st.columns(2)

                    with result_col1:

                        st.metric(
                            "Predicted Grade",
                            result["class"]
                        )

                    with result_col2:

                        st.metric(
                            "Confidence",
                            f"{result['confidence'] * 100:.2f}%"
                        )

                    st.markdown(
                        f"**Prediction:** {result['class_name']}"
                    )

                    st.divider()

                    # ======================================
                    # 10. Medical Advice
                    # ======================================

                    grade = result["class"]

                    st.subheader("Result Interpretation")

                    with st.container(border=True):

                        st.markdown(
                            f"**Grade {grade}**"
                        )

                        st.write(ADVICE[grade])

                    st.caption(
                        "This AI result is an educational screening estimate, "
                        "not a medical diagnosis. Professional evaluation "
                        "by a qualified ophthalmologist is required."
                    )

                except Exception as error:

                    st.error(
                        f"Prediction failed: {error}"
                    )

    except Exception:

        st.error(
            "Unable to open this image. "
            "Please upload a valid JPG or PNG image."
        )
