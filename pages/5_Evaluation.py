"""
Streamlit Evaluation & Explainability Page (Student 5 - Ghadah).
Bilingual (English & Arabic) interface displaying model performance metrics,
confusion matrix, interactive Grad-CAM heatmaps, and qualitative error analysis.
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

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

st.set_page_config(
    page_title="Model Evaluation & Grad-CAM | التقييم والتفسير",
    page_icon="📊",
    layout="wide",
)

# Bilingual explanations for each DR severity class
CLASS_EXPLANATIONS = {
    0: {
        "en_name": "No Diabetic Retinopathy (Class 0)",
        "ar_name": "سليم - لا يوجد اعتلال شبكية سكري (الدرجة 0)",
        "en_desc": "The heatmap shows no concentrated abnormal lesions; the model focused on normal retinal background and healthy blood vessels.",
        "ar_desc": "تُظهر الخريطة الحرارية عدم وجود بقع غير طبيعية مركّزة؛ حيث ركّز النموذج على الخلفية الطبيعية للشبكية والأوعية الدموية السليمة.",
    },
    1: {
        "en_name": "Mild Diabetic Retinopathy (Class 1)",
        "ar_name": "اعتلال شبكية سكري خفيف (الدرجة 1)",
        "en_desc": "Highlighted warm regions (red/yellow) indicate small localized areas where early microaneurysms may be present.",
        "ar_desc": "تشير المناطق الدافئة الملوّنة (الأحمر والأصفر) إلى نقاط صغيرة محدودة قد تحتوي على تمددات وعائية دقيقة في مراحلها الأولى.",
    },
    2: {
        "en_name": "Moderate Diabetic Retinopathy (Class 2)",
        "ar_name": "اعتلال شبكية سكري متوسط (الدرجة 2)",
        "en_desc": "The model concentrated on multiple suspicious regions along retinal vessels showing moderate vascular changes or small hemorrhages.",
        "ar_desc": "ركّز النموذج على عدة مناطق مشتبه بها على امتداد الأوعية الدموية تُظهر تغيرات متوسطة أو نزيفاً بسيطاً في الشبكية.",
    },
    3: {
        "en_name": "Severe Diabetic Retinopathy (Class 3)",
        "ar_name": "اعتلال شبكية سكري شديد (الدرجة 3)",
        "en_desc": "Strong activation zones highlight widespread retinal abnormalities and blocked blood vessel regions requiring prompt specialist review.",
        "ar_desc": "تُبرز مناطق التركيز القوية وجود تغيرات واسعة في الشبكية وضعفاً في التروية الدموية مما يستدعي مراجعة عاجلة لطبيب العيون.",
    },
    4: {
        "en_name": "Proliferative Diabetic Retinopathy (Class 4)",
        "ar_name": "اعتلال شبكية سكري متقدم / تكاثري (الدرجة 4)",
        "en_desc": "Intense heatmap focus reflects advanced retinal changes and fragile abnormal vessel growth; urgent ophthalmologist evaluation is advised.",
        "ar_desc": "يعكس التركيز الحراري العالي تغيرات متقدمة في الشبكية ونمو أوعية دموية غير طبيعية؛ يُنصح بالتقييم الطبي العاجل لدى طبيب العيون.",
    },
}


def bi(en_text: str, ar_text: str, lang_mode: str) -> str:
    """Return text formatted according to the selected language mode."""
    if lang_mode == "English":
        return en_text
    if lang_mode == "العربية":
        return ar_text
    return f"{en_text} | {ar_text}"


# ==========================================
# Header & Language Switcher
# ==========================================
lang_mode = st.radio(
    "Language / اللغة",
    options=["Bilingual (EN / عربي)", "English", "العربية"],
    horizontal=True,
)

st.title(
    bi(
        "📊 Model Evaluation & Grad-CAM Explainability",
        "📊 تقييم النموذج والتفسير البصري (Grad-CAM)",
        lang_mode,
    )
)
st.markdown(
    bi(
        "Quantitative performance evaluation of **EfficientNetB0** on the test set and visual explanation of predictions using **Grad-CAM** heatmaps.",
        "تقييم الأداء الرقمي لنموذج **EfficientNetB0** على بيانات الاختبار، وتفسير قراراته بصرياً باستخدام الخرائط الحرارية (**Grad-CAM**).",
        lang_mode,
    )
)
st.divider()


@st.cache_resource
def get_cached_model():
    """Load and cache the trained Keras model."""
    return load_trained_model()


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

    errors_df = pd.read_csv(errors_file) if errors_file.exists() else None
    return {
        "metrics": metrics,
        "cm_path": cm_file if cm_file.exists() else None,
        "cm_norm_path": cm_norm_file if cm_norm_file.exists() else None,
        "errors_df": errors_df,
    }


# ==========================================
# Section 1: Quantitative Metrics & Confusion Matrix
# ==========================================
st.header(
    bi(
        "1. Performance Metrics & Confusion Matrix",
        "1. مقاييس الأداء ومصفوفة الارتباك",
        lang_mode,
    )
)

saved_data = load_saved_results()

if saved_data is None and DEFAULT_SPLIT_CSV.exists() and MODEL_PATH.exists():
    if st.button(
        bi(
            "▶️ Run Evaluation on Test Split",
            "▶️ تشغيل التقييم على بيانات الاختبار",
            lang_mode,
        )
    ):
        with st.spinner(
            bi(
                "Evaluating model on test images...",
                "جاري تقييم النموذج على صور الاختبار...",
                lang_mode,
            )
        ):
            try:
                evaluate_model_on_test_split(save_artifacts=True)
                saved_data = load_saved_results()
                st.success(
                    bi(
                        "Evaluation completed and saved successfully!",
                        "تم حساب وحفظ نتائج التقييم بنجاح!",
                        lang_mode,
                    )
                )
            except Exception as exc:
                logger.exception("Evaluation failed")
                st.error(
                    bi(
                        f"Error during evaluation: {exc}",
                        f"حدث خطأ أثناء تشغيل التقييم: {exc}",
                        lang_mode,
                    )
                )

if saved_data is not None:
    metrics = saved_data["metrics"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        bi("Test Accuracy", "دقة الاختبار", lang_mode),
        f"{metrics['accuracy'] * 100:.2f}%",
    )
    col2.metric(
        bi("Macro F1-Score", "متوسط F1 الكلي", lang_mode),
        f"{metrics['f1_macro']:.4f}",
    )
    col3.metric(
        bi("Weighted F1-Score", "متوسط F1 الموزون", lang_mode),
        f"{metrics['f1_weighted']:.4f}",
    )
    col4.metric(
        bi("Test Samples", "عدد صور الاختبار", lang_mode),
        metrics.get("total_test_samples", "N/A"),
    )

    st.subheader(
        bi(
            "Per-Class Classification Report",
            "تفاصيل الأداء لكل درجة من درجات المرض",
            lang_mode,
        )
    )
    per_class = metrics.get("per_class_report", {})
    class_rows = []
    for class_id, class_label in DR_CLASS_NAMES.items():
        if class_label in per_class:
            row = per_class[class_label]
            class_rows.append(
                {
                    "Class / الدرجة": f"{CLASS_EXPLANATIONS[class_id]['en_name']} | {CLASS_EXPLANATIONS[class_id]['ar_name']}",
                    "Precision / الدقة": round(row["precision"], 4),
                    "Recall / الاستدعاء": round(row["recall"], 4),
                    "F1-Score": round(row["f1-score"], 4),
                    "Support / العدد": int(row["support"]),
                }
            )
    if class_rows:
        st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)

    st.subheader(bi("Confusion Matrix", "مصفوفة الارتباك", lang_mode))
    normalize_cm = st.checkbox(
        bi(
            "Show Normalized Confusion Matrix (%)",
            "عرض مصفوفة الارتباك بالنسب المئوية",
            lang_mode,
        ),
        value=False,
    )
    selected_cm = saved_data["cm_norm_path"] if normalize_cm else saved_data["cm_path"]
    if selected_cm and selected_cm.exists():
        st.image(str(selected_cm), use_container_width=False, width=650)
    else:
        st.info(
            bi(
                "Confusion matrix image is not available yet.",
                "صورة مصفوفة الارتباك غير متوفرة حالياً.",
                lang_mode,
            )
        )
else:
    st.warning(
        bi(
            "⚠️ Evaluation summary (`results/evaluation_summary.json`) is not generated yet. Run `py src/evaluation.py` locally after preparing `data/split_metadata.csv`.",
            "⚠️ ملف نتائج التقييم (`results/evaluation_summary.json`) غير موجود بعد. شغّلي `py src/evaluation.py` محلياً بعد تجهيز `data/split_metadata.csv`.",
            lang_mode,
        )
    )

st.divider()

# ==========================================
# Section 2: Interactive Grad-CAM Explainability
# ==========================================
st.header(
    bi(
        "2. Visual Explainability (Grad-CAM Heatmap)",
        "2. التفسير البصري لقرار النموذج (الخريطة الحرارية Grad-CAM)",
        lang_mode,
    )
)
st.markdown(
    bi(
        "**Grad-CAM** highlights the retinal regions that influenced the CNN's decision most (warm **red/yellow** zones indicate higher model attention).",
        "تُظهر تقنية **Grad-CAM** مناطق قاع العين التي أثّرت في قرار الشبكة العصبية (الألوان الدافئة **الأحمر والأصفر** تدل على أعلى تركيز للنموذج).",
        lang_mode,
    )
)

if not MODEL_PATH.exists():
    st.error(
        bi(
            "❌ Trained model not found at `models/efficientnetb0_dr.keras`.",
            "❌ ملف النموذج المدرب غير موجود في `models/efficientnetb0_dr.keras`.",
            lang_mode,
        )
    )
else:
    uploaded_file = st.file_uploader(
        bi(
            "Upload a retinal fundus image to generate Grad-CAM (PNG, JPG, JPEG)",
            "ارفع صورة قاع عين لتوليد الخريطة الحرارية (PNG, JPG, JPEG)",
            lang_mode,
        ),
        type=["png", "jpg", "jpeg"],
        key="gradcam_uploader",
    )
    alpha = st.slider(
        bi(
            "Heatmap Overlay Opacity",
            "شفافية الخريطة الحرارية",
            lang_mode,
        ),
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
                    bi(
                        "⚠️ Image dimensions are too small; please upload a clear retinal image.",
                        "⚠️ أبعاد الصورة صغيرة جداً؛ يرجى رفع صورة قاع عين واضحة.",
                        lang_mode,
                    )
                )
            else:
                with st.spinner(
                    bi(
                        "Analyzing retinal image and generating Grad-CAM...",
                        "جاري تحليل الصورة وتوليد خريطة Grad-CAM...",
                        lang_mode,
                    )
                ):
                    model = get_cached_model()
                    gradcam_result = create_gradcam_overlay(pil_image, model, alpha=alpha)

                pred_id = gradcam_result["predicted_class"]
                conf_pct = gradcam_result["confidence"] * 100
                info = CLASS_EXPLANATIONS.get(pred_id, CLASS_EXPLANATIONS[0])

                st.success(
                    bi(
                        f"**Predicted Severity:** {info['en_name']} | **Confidence:** {conf_pct:.2f}%",
                        f"**التشخيص المتوقع:** {info['ar_name']} | **نسبة الثقة:** {conf_pct:.2f}%",
                        lang_mode,
                    )
                )

                # Simple Bilingual Explanation Box
                if lang_mode in ["Bilingual (EN / عربي)", "English"]:
                    st.info(f"**English Interpretation:** {info['en_desc']}")
                if lang_mode in ["Bilingual (EN / عربي)", "العربية"]:
                    st.info(f"**التفسير المبسط بالعربية:** {info['ar_desc']}")

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.image(
                        gradcam_result["original_rgb"],
                        caption=bi("1. Original Image", "1. الصورة الأصلية", lang_mode),
                        use_container_width=True,
                    )
                with c2:
                    st.image(
                        gradcam_result["preprocessed_rgb"],
                        caption=bi(
                            "2. Ben Graham Preprocessed",
                            "2. بعد معالجة Ben Graham",
                            lang_mode,
                        ),
                        use_container_width=True,
                    )
                with c3:
                    st.image(
                        gradcam_result["overlay_rgb"],
                        caption=bi(
                            "3. Grad-CAM Focus Overlay",
                            "3. خريطة التركيز الحرارية",
                            lang_mode,
                        ),
                        use_container_width=True,
                    )

        except (UnidentifiedImageError, OSError):
            st.error(
                bi(
                    "❌ Invalid or corrupted image file. Please upload a valid JPG or PNG image.",
                    "❌ الملف المرفوع تالف أو ليس صورة صالحة. يرجى رفع صورة بصيغة JPG أو PNG.",
                    lang_mode,
                )
            )
        except Exception as exc:
            logger.exception("Grad-CAM generation error")
            st.error(
                bi(
                    f"❌ Failed to analyze image: {exc}",
                    f"❌ تعذّر تحليل الصورة: {exc}",
                    lang_mode,
                )
            )

st.divider()

# ==========================================
# Section 3: Error Analysis & Limitations
# ==========================================
st.header(
    bi(
        "3. Qualitative Error Analysis & Limitations",
        "3. تحليل الأخطاء والقيود",
        lang_mode,
    )
)

if saved_data is not None and saved_data.get("errors_df") is not None:
    errors_df = saved_data["errors_df"]
    st.markdown(
        bi(
            f"Top **{len(errors_df)}** misclassified test cases (sorted by severity gap and confidence):",
            f"أبرز **{len(errors_df)}** حالات أخطأ النموذج في تصنيفها من مجموعة الاختبار (مرتبة حسب الفارق بين الدرجة الحقيقية والمتوقعة):",
            lang_mode,
        )
    )
    st.dataframe(errors_df, use_container_width=True, hide_index=True)

with st.expander(
    bi(
        "📌 Key Error Patterns & System Limitations",
        "📌 أبرز أسباب أخطاء النموذج وقيود النظام",
        lang_mode,
    ),
    expanded=True,
):
    if lang_mode in ["Bilingual (EN / عربي)", "English"]:
        st.markdown(
            """
            **English Summary:**
            - **Adjacent Class Overlap:** Most misclassifications occur between neighboring severity grades (e.g., `Mild (1)` vs. `Moderate (2)`) due to subtle visual differences in early microvascular lesions.
            - **Class Imbalance:** The dataset has significantly more `No DR (0)` and `Moderate (2)` samples compared to `Severe (3)` and `Proliferative (4)` cases.
            - **Image Quality Sensitivity:** Variations in fundus camera lighting, blur, or lens opacity can reduce attention accuracy on fine vessels.
            - **Clinical Disclaimer:** This application is an AI screening aid and does not replace a certified ophthalmologist's diagnosis.
            """
        )
    if lang_mode in ["Bilingual (EN / عربي)", "العربية"]:
        st.markdown(
            """
            **الملخص بالعربية:**
            - **التداخل بين الدرجات المتجاورة:** تحدث أغلب الأخطاء بين الدرجات المتقاربة (مثل الخفيفة `1` والمتوسطة `2`) لتشابه التغيرات الوعائية الدقيقة في المراحل المبكرة.
            - **عدم توازن البيانات:** تتركز أغلب صور البيانات في الفئة السليمة (`0`) والمتوسطة (`2`) مقارنة بقلة عينات الحالات المتقدمة (`3` و `4`).
            - **التأثر بجودة التصوير:** اختلاف إضاءة كاميرا قاع العين أو وجود ضبابية يؤثر على وضوح الأوعية الدموية الدقيقة.
            - **تنبيه طبي:** هذا النظام أداة مساعدة للفحص الأولي (Screening) ولا يُغني عن التشخيص السريري لطبيب العيون.
            """
        )