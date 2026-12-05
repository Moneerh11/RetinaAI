import sys
from pathlib import Path

import streamlit as st
from ui_theme import apply_theme

apply_theme()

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
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ui_theme import apply_theme
import eda

apply_theme()

st.title("2. Explore the Data")


@st.cache_data
def get_data():
    return eda.load_cleaned_data()


@st.cache_data
def get_stats(per_grade):
    return eda.compute_image_stats(get_data(), per_grade=per_grade)


# Load data
try:
    df = get_data()
except FileNotFoundError:
    st.error("cleaned_metadata.csv not found. Run `python src/data_loader.py` first.")
    st.stop()


st.write(f"Total images: **{len(df)}**")


# 1. Class distribution
st.subheader("Class Distribution")

counts, fig = eda.class_distribution(df)

# Presentation only: customize the existing chart
fig.set_size_inches(9, 4.5)

ax = fig.axes[0]

retina_colors = [
    "#8D3028",
    "#B56559",
    "#D99597",
    "#E99A9C",
    "#F2C6C7"
]

for bar, color in zip(ax.patches, retina_colors):
    bar.set_facecolor(color)
    bar.set_edgecolor("white")
    bar.set_linewidth(1.2)

# Remove duplicate chart title
ax.set_title("")

ax.set_xlabel("DR Grade", color="#70413D", fontsize=11)
ax.set_ylabel("Number of Images", color="#70413D", fontsize=11)

ax.tick_params(axis="both", colors="#70413D", labelsize=10)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#E8C9C8")
ax.spines["bottom"].set_color("#E8C9C8")

ax.grid(axis="y", linestyle="--", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

st.pyplot(fig, use_container_width=True)


# 2. Sample images per grade
st.subheader("Sample Images per Grade")

grade = st.selectbox(
    "Choose DR grade",
    sorted(df["classe"].unique()),
    key="sample_images_grade"
)

n = st.slider("Number of images", 1, 6, 4)

try:
    st.pyplot(eda.sample_images(df, grade, n=n))
except ValueError as e:
    st.warning(str(e))


# 3. Image statistics
st.subheader("Image Size and Brightness")

per_grade = st.slider(
    "Images sampled per grade",
    10, 100, 50,
    step=10
)

if st.button("Compute Statistics"):
    with st.spinner("Reading images..."):
        stats = get_stats(per_grade)

    if stats.empty:
        st.warning("No images could be read.")
    else:
        st.pyplot(eda.plot_image_stats(stats))

        st.dataframe(
            stats.groupby("classe")[["brightness", "contrast"]].mean(),
            use_container_width=True
        )
