import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import eda

st.title("2. Explore the data ")


@st.cache_data
def get_data():
    return eda.load_cleaned_data()


@st.cache_data
def get_stats(per_grade):
    return eda.compute_image_stats(get_data(), per_grade=per_grade)


# Handle missing data instead of crashing
try:
    df = get_data()
except FileNotFoundError:
    st.error("cleaned_metadata.csv not found. Run `python src/data_loader.py` first.")
    st.stop()

st.write(f"Total images: **{len(df)}**")

# 1) Class distribution
st.subheader("Class distribution")
counts, fig = eda.class_distribution(df)
st.pyplot(fig)

# 2) Sample images per grade
st.subheader("Sample images per grade")
grade = st.selectbox("Choose DR grade", sorted(df["classe"].unique()))
n = st.slider("Number of images", 1, 6, 4)
try:
    st.pyplot(eda.sample_images(df, grade, n=n))
except ValueError as e:
    st.warning(str(e))

# 3) Size and brightness statistics
st.subheader("Image size and brightness")
per_grade = st.slider("Images sampled per grade", 10, 100, 50, step=10)
if st.button("Compute statistics"):
    with st.spinner("Reading images..."):
        stats = get_stats(per_grade)
    if stats.empty:
        st.warning("No images could be read.")
    else:
        st.pyplot(eda.plot_image_stats(stats))
        st.dataframe(stats.groupby("classe")[["brightness", "contrast"]].mean())