import streamlit as st
from PIL import Image
from pathlib import Path

from predict import load_trained_model, predict_image


# ==========================================
# 1. Page Configuration
# ==========================================

st.set_page_config(
    page_title="RetinaAI - Screening",
    page_icon="👁️",
    layout="wide"
)


# ==========================================
# 2. Model Configuration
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
# 3. Medical Advice
# ==========================================

ADVICE = {
    0: {
        "en": "No signs of diabetic retinopathy were detected by the AI model. Continue regular diabetic eye examinations.",
        "ar": "لم يكتشف النموذج علامات لاعتلال الشبكية السكري. استمر في إجراء فحوصات العين الدورية."
    },

    1: {
        "en": "The result suggests mild diabetic retinopathy. Consult an eye specialist for evaluation and follow-up.",
        "ar": "تشير النتيجة إلى احتمال وجود اعتلال شبكية سكري خفيف. يرجى مراجعة طبيب عيون للتقييم والمتابعة."
    },

    2: {
        "en": "The result suggests moderate diabetic retinopathy. Please arrange an eye specialist examination.",
        "ar": "تشير النتيجة إلى احتمال وجود اعتلال شبكية سكري متوسط. يرجى ترتيب موعد مع طبيب عيون للفحص."
    },

    3: {
        "en": "The result suggests severe diabetic retinopathy. Please seek prompt evaluation by an eye specialist.",
        "ar": "تشير النتيجة إلى احتمال وجود اعتلال شبكية سكري شديد. يرجى مراجعة طبيب عيون في أقرب وقت للتقييم."
    },

    4: {
        "en": "The result suggests proliferative diabetic retinopathy. Please seek prompt evaluation by an ophthalmologist.",
        "ar": "تشير النتيجة إلى احتمال وجود اعتلال شبكية سكري تكاثري. يرجى مراجعة طبيب عيون في أقرب وقت."
    }
}


# ==========================================
# 4. Page Title
# ==========================================

st.title("Diabetic Retinopathy Screening")

st.write(
    "Upload a retinal fundus image to screen "
    "for diabetic retinopathy."
)

st.info(
    "The AI model classifies retinal images "
    "into five diabetic retinopathy severity classes."
)


# ==========================================
# 5. Image Upload
# ==========================================

uploaded_file = st.file_uploader(
    "Upload a retinal image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 6. Display Image
# ==========================================

if uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Retinal Image",
            use_container_width=True
        )

        # ======================================
        # 7. Screening Button
        # ======================================

        if st.button("Start Screening"):

            if not MODEL_PATH.exists():

                st.warning(
                    "The AI model is not available. "
                    "Please check the model file."
                )

            else:

                try:

                    with st.spinner("Analyzing retinal image..."):

                        model = get_model()

                        result = predict_image(image, model)

                    st.success("Screening completed!")

                    # ======================================
                    # 8. Screening Results
                    # ======================================

                    st.subheader("Screening Results")

                    st.metric(
                        "Predicted Grade",
                        result["class"]
                    )

                    st.write(
                        "**Prediction:**",
                        result["class_name"]
                    )

                    st.metric(
                        "Confidence",
                        f"{result['confidence'] * 100:.2f}%"
                    )

                    # ======================================
                    # 9. Medical Advice
                    # ======================================

                    grade = result["class"]

                    st.subheader("Medical Advice")

                    st.info(
                        f"**English Advice:** {ADVICE[grade]['en']}"
                        "\n\n"
                        f"**النصيحة باللغة العربية:** {ADVICE[grade]['ar']}"
                    )

                    st.caption(
                        "This AI result is an educational screening estimate, "
                        "not a medical diagnosis. Professional evaluation is required."
                    )

                except Exception as error:

                    st.error(f"Prediction failed: {error}")

    except Exception:

        st.error(
            "Unable to open this image. "
            "Please upload a valid JPG or PNG image."
        )