
import streamlit as st


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="RetinaAI | Home Page",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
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

    .hero {
        background: linear-gradient(
            120deg,
            #762D43 0%,
            #98576B 100%
        );
        padding: 38px 36px;
        border-radius: 18px;
        margin-bottom: 25px;
        color: white;
    }

    .hero h1 {
        color: white !important;
        font-size: 2.35rem;
        margin-bottom: 12px;
    }

    .hero p {
        color: #F8EDEF;
        font-size: 1.05rem;
        line-height: 1.7;
        margin-bottom: 0;
    }

    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E9D3D9;
        border-left: 5px solid #B97888;
        border-radius: 13px;
        padding: 22px;
        min-height: 155px;
        margin-bottom: 16px;
    }

    .section-card h3 {
        color: #762D43 !important;
        font-size: 1.12rem;
        margin-top: 0;
        margin-bottom: 10px;
    }

    .section-card p {
        color: #39343A;
        font-size: 0.94rem;
        line-height: 1.6;
        margin-bottom: 0;
    }

    .module-number {
        color: #D98A82;
        font-weight: 700;
        font-size: 0.85rem;
        margin-bottom: 8px;
    }

    .disclaimer {
        background-color: #F5E7EA;
        border: 1px solid #E9D3D9;
        border-radius: 12px;
        padding: 18px 22px;
        color: #39343A;
        line-height: 1.7;
    }

    hr {
        border-color: #E9D3D9;
    }

    [data-testid="stSidebar"] {
        background-color: #F7ECEF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 3. Hero Section
# ==========================================

st.markdown(
    """
    <div class="hero">
        <h1>RetinaAI</h1>
        <p>
            AI-Based Diabetic Retinopathy Screening
        </p>
        <p>
            An intelligent deep learning system designed to assist
            in the early screening of diabetic retinopathy using
            retinal fundus images across five severity grades.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 4. Introduction
# ==========================================

st.header("Welcome to RetinaAI")

st.markdown(
    """
    RetinaAI uses **EfficientNetB0** to analyze retinal fundus
    images and classify diabetic retinopathy into five severity
    grades, from **No DR (Grade 0)** to
    **Proliferative DR (Grade 4)**.

    The system also provides image preprocessing, model
    evaluation, and visual explanations through Grad-CAM.
    """
)

st.divider()


# ==========================================
# 5. System Modules
# ==========================================

st.header("Explore the System")

st.markdown(
    "Use the sidebar to navigate through the different modules."
)

col1, col2 = st.columns(2, gap="large")

with col1:

    st.markdown(
        """
        <div class="section-card">
            <div class="module-number">MODULE 02</div>
            <h3>Explore the Data</h3>
            <p>
                Inspect dataset class distributions, retinal
                image samples, image dimensions, brightness,
                and contrast statistics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-card">
            <div class="module-number">MODULE 04</div>
            <h3>Diabetic Retinopathy Screening</h3>
            <p>
                Upload a retinal fundus image and receive an
                AI-based severity prediction with confidence
                information and screening guidance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:

    st.markdown(
        """
        <div class="section-card">
            <div class="module-number">MODULE 03</div>
            <h3>Image Preprocessing</h3>
            <p>
                Explore the preprocessing pipeline, including
                Ben Graham normalization, image blending,
                resizing, dataset splitting, and augmentation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="section-card">
            <div class="module-number">MODULE 05</div>
            <h3>Evaluation & Explainability</h3>
            <p>
                Review model performance metrics, confusion
                matrices, classification reports, error analysis,
                and Grad-CAM visual explanations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.divider()


# ==========================================
# 6. Medical Disclaimer
# ==========================================

st.header("Important Medical Notice")

st.markdown(
    """
    <div class="disclaimer">
        <strong>Medical Disclaimer</strong><br><br>
        RetinaAI is an academic screening prototype developed
        for ARTI 303. Its predictions are intended for educational
        and research purposes only and must not be considered
        a clinical diagnosis or a substitute for professional
        evaluation by a qualified ophthalmologist.
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# 7. Footer
# ==========================================

st.markdown(
    """
    <br>
    <div style="text-align:center; color:#987783; font-size:0.85rem;">
        RetinaAI | AI-Based Diabetic Retinopathy Screening
    </div>
    """,
    unsafe_allow_html=True,
)
