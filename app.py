import streamlit as st

st.set_page_config(
    page_title="RetinaAI | Diabetic Retinopathy Screening",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("👁️ RetinaAI: AI-Based Diabetic Retinopathy Screening")
st.subheader("نظام الكشف الذكي عن اعتلال الشبكية السكري وتفسير القرارات بالذكاء الاصطناعي")

st.markdown(
    """
    Welcome to **RetinaAI**, an end-to-end deep learning system designed to assist in early screening 
    of Diabetic Retinopathy (DR) from retinal fundus images across five severity grades (`0: No DR` to `4: Proliferative DR`).
    
    مرحبًا بكم في **RetinaAI**، نظام متكامل يعتمد على التعلم العميق للمساعدة في الفحص الأولي لاعتلال الشبكية السكري 
    من خلال صور قاع العين عبر خمس درجات سريرية، مع توفير تفسير بصري لقرارات النموذج.
    """
)

st.divider()

st.markdown("### 🧭 System Modules | أقسام النظام (استخدم القائمة الجانبية للتنقل)")

col1, col2 = st.columns(2)

with col1:
    st.info(
        "**📊 2. Explore (استكشاف البيانات)**\n\n"
        "Inspect dataset class distributions, image dimensions, and brightness statistics across DR severity grades."
    )
    st.info(
        "**🩺 4. Screening (الفحص الذكي)**\n\n"
        "Upload a retinal fundus scan to run `EfficientNetB0` inference and receive severity predictions with bilingual guidance."
    )

with col2:
    st.info(
        "**⚙️ 3. Preprocess (معالجة الصور)**\n\n"
        "Compare raw fundus images against Ben Graham illumination normalization, contrast enhancement, and resizing."
    )
    st.info(
        "**🔍 5. Evaluation & Grad-CAM (التقييم والتفسير البصري)**\n\n"
        "Review test metrics (`53.15%` Accuracy, `0.5239` Macro F1), confusion matrices, error analysis, and interactive Grad-CAM heatmaps."
    )

st.divider()

st.warning(
    "⚠️ **Medical Disclaimer | تنبيه طبي:** This application is an academic screening prototype developed for `ARTI 303` "
    "and does not replace a formal clinical diagnosis by a certified ophthalmologist."
)
