"""
Unit tests for src/evaluation.py (Student 5 - Ghadah).
"""

import matplotlib.figure
import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    compute_classification_metrics,
    extract_misclassified_samples,
    plot_confusion_matrix,
)


def test_compute_classification_metrics_valid():
    y_true = [0, 1, 2, 3, 4, 0, 2]
    y_pred = [0, 1, 2, 2, 4, 1, 2]
    metrics = compute_classification_metrics(y_true, y_pred)

    assert "accuracy" in metrics
    assert "f1_macro" in metrics
    assert "per_class_report" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["accuracy"] == pytest.approx(5 / 7, rel=1e-3)


def test_compute_classification_metrics_invalid_inputs():
    with pytest.raises(ValueError):
        compute_classification_metrics([], [])

    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], [0, 1, 2])


def test_plot_confusion_matrix_returns_figure():
    y_true = [0, 1, 2, 3, 4]
    y_pred = [0, 2, 2, 3, 4]
    fig = plot_confusion_matrix(y_true, y_pred, normalize=True)
    assert isinstance(fig, matplotlib.figure.Figure)


def test_extract_misclassified_samples():
    df_test = pd.DataFrame(
        {
            "processed_image_path": ["a.png", "b.png", "c.png"],
            "classe": [0, 1, 4],
        }
    )
    y_true = [0, 1, 4]
    y_pred = [0, 2, 1]
    y_probs = np.array(
        [
            [0.9, 0.05, 0.02, 0.02, 0.01],
            [0.1, 0.30, 0.50, 0.05, 0.05],
            [0.05, 0.60, 0.15, 0.10, 0.10],
        ]
    )

    errors = extract_misclassified_samples(df_test, y_true, y_pred, y_probs=y_probs)
    assert len(errors) == 2
    assert errors.iloc[0]["severity_gap"] == 3
    assert "confidence" in errors.columns