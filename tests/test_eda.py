"""Unit tests for src/eda.py (use tiny synthetic images, no real data needed)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed when testing

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import eda


@pytest.fixture
def sample_df(tmp_path, monkeypatch):
    """Build 6 small fake images (grades 0, 1, 2 -> 2 images each)."""
    monkeypatch.setattr(eda, "PROJECT_ROOT", tmp_path)
    rows = []
    for grade in [0, 1, 2]:
        for i in range(2):
            name = f"img_{grade}_{i}"
            arr = np.full((40, 60, 3), 100, dtype=np.uint8)  # width=60, height=40
            Image.fromarray(arr).save(tmp_path / f"{name}.jpg", quality=100)
            rows.append({"image_id": name, "classe": grade, "image_path": f"{name}.jpg"})
    yield pd.DataFrame(rows)
    plt.close("all")


def test_class_distribution_counts(sample_df):
    counts, fig = eda.class_distribution(sample_df)
    assert counts.to_dict() == {0: 2, 1: 2, 2: 2}
    assert fig is not None


def test_sample_images_returns_figure(sample_df):
    fig = eda.sample_images(sample_df, grade=1, n=2)
    assert len(fig.axes) == 2


def test_sample_images_invalid_grade_raises(sample_df):
    with pytest.raises(ValueError):
        eda.sample_images(sample_df, grade=4)


def test_sample_images_missing_file_does_not_crash(sample_df, tmp_path):
    (tmp_path / "img_0_0.jpg").unlink()
    fig = eda.sample_images(sample_df, grade=0, n=2)
    assert fig is not None


def test_compute_image_stats_values(sample_df):
    stats = eda.compute_image_stats(sample_df, per_grade=2)
    assert len(stats) == 6
    assert set(stats.columns) == {
        "image_id", "classe", "width", "height", "brightness", "contrast"
    }
    assert (stats["width"] == 60).all()
    assert (stats["height"] == 40).all()
    assert stats["brightness"].iloc[0] == pytest.approx(100, abs=1)
    assert stats["contrast"].iloc[0] == pytest.approx(0, abs=1)


def test_compute_image_stats_skips_missing_images(sample_df, tmp_path):
    (tmp_path / "img_2_1.jpg").unlink()
    stats = eda.compute_image_stats(sample_df, per_grade=2)
    assert len(stats) == 5


def test_plot_image_stats_empty_raises():
    with pytest.raises(ValueError):
        eda.plot_image_stats(pd.DataFrame())


def test_load_cleaned_data_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(eda, "load_config", lambda: {"output_path": "nope.csv"})
    with pytest.raises(FileNotFoundError):
        eda.load_cleaned_data()