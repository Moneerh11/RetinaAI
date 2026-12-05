"""
Evaluation module for Diabetic Retinopathy Screening (Student 5 - Ghadah).
Computes classification metrics, generates confusion matrix plots, extracts
misclassified samples, and evaluates the trained EfficientNetB0 model.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "efficientnetb0_dr.keras"
DEFAULT_SPLIT_CSV = PROJECT_ROOT / "data" / "balanced_metadata.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
IMAGE_SIZE = (224, 224)

DR_CLASS_NAMES: Dict[int, str] = {
    0: "No DR (0)",
    1: "Mild (1)",
    2: "Moderate (2)",
    3: "Severe (3)",
    4: "Proliferative (4)",
}


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Load project configuration from JSON file."""
    path = Path(config_path)
    if not path.exists():
        logger.error("Configuration file not found at: %s", config_path)
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    logger.info("Loaded configuration from %s", config_path)
    return config


def compute_classification_metrics(
    y_true: np.ndarray | List[int],
    y_pred: np.ndarray | List[int],
    valid_classes: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Compute overall and per-class evaluation metrics."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    if y_true_arr.size == 0 or y_pred_arr.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true_arr.shape} vs y_pred {y_pred_arr.shape}"
        )

    labels = valid_classes if valid_classes is not None else [0, 1, 2, 3, 4]
    target_names = [DR_CLASS_NAMES.get(c, str(c)) for c in labels]

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )

    per_class = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )

    logger.info(
        "Evaluation complete | Accuracy: %.4f | Macro F1: %.4f | Weighted F1: %.4f",
        acc,
        f1_macro,
        f1_weighted,
    )

    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(prec_weighted), 4),
        "recall_weighted": round(float(rec_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "per_class_report": per_class,
    }


def plot_confusion_matrix(
    y_true: np.ndarray | List[int],
    y_pred: np.ndarray | List[int],
    valid_classes: Optional[List[int]] = None,
    normalize: bool = False,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Generate a Confusion Matrix heatmap figure."""
    labels = valid_classes if valid_classes is not None else [0, 1, 2, 3, 4]
    tick_labels = [DR_CLASS_NAMES.get(c, str(c)) for c in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_display = np.zeros_like(cm, dtype=float)
        np.divide(cm, row_sums, out=cm_display, where=row_sums != 0)
        fmt = ".2f"
        title = "Normalized Confusion Matrix (Diabetic Retinopathy)"
    else:
        cm_display = cm
        fmt = "d"
        title = "Confusion Matrix (Diabetic Retinopathy)"

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Severity", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Severity", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        logger.info("Saved confusion matrix plot to %s", save_path)

    return fig


def extract_misclassified_samples(
    df_test: pd.DataFrame,
    y_true: np.ndarray | List[int],
    y_pred: np.ndarray | List[int],
    y_probs: Optional[np.ndarray] = None,
    top_n: int = 10,
) -> pd.DataFrame:
    """Identify and return misclassified samples for qualitative error analysis."""
    if len(df_test) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("df_test, y_true, and y_pred must have the same length.")

    results = df_test.copy().reset_index(drop=True)
    results["true_label"] = np.asarray(y_true)
    results["pred_label"] = np.asarray(y_pred)
    results["true_name"] = results["true_label"].map(DR_CLASS_NAMES)
    results["pred_name"] = results["pred_label"].map(DR_CLASS_NAMES)
    results["severity_gap"] = (results["true_label"] - results["pred_label"]).abs()

    if y_probs is not None:
        probs_arr = np.asarray(y_probs)
        results["confidence"] = np.max(probs_arr, axis=1).round(4)

    misclassified = results[results["true_label"] != results["pred_label"]].copy()
    sort_cols = (
        ["severity_gap", "confidence"]
        if "confidence" in misclassified
        else ["severity_gap"]
    )
    misclassified = misclassified.sort_values(by=sort_cols, ascending=False).head(top_n)

    logger.info(
        "Found %d misclassified samples out of %d total.",
        len(results[results["true_label"] != results["pred_label"]]),
        len(results),
    )
    return misclassified


def evaluate_model_on_test_split(
    model_path: Path = DEFAULT_MODEL_PATH,
    split_csv_path: Path = DEFAULT_SPLIT_CSV,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """
    Load the trained model and run full evaluation on the test split from split_metadata.csv.
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Trained model not found at {model_path}")
    if not Path(split_csv_path).exists():
        raise FileNotFoundError(
            f"Split metadata not found at {split_csv_path}. Run preprocessing/split first."
        )

    df = pd.read_csv(split_csv_path)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("No rows with split == 'test' found in split_metadata.csv.")

    test_df["full_image_path"] = test_df["processed_image_path"].apply(
        lambda p: str(PROJECT_ROOT / Path(str(p).replace("\\", "/")))
    )
    test_df["classe"] = test_df["classe"].astype(int)

    def _load_test_image(path_tensor):
        img_bytes = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMAGE_SIZE)
        return tf.cast(img, tf.float32)

    ds = (
        tf.data.Dataset.from_tensor_slices(test_df["full_image_path"].values)
        .map(_load_test_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(16)
        .prefetch(tf.data.AUTOTUNE)
    )

    logger.info("Loading model from %s...", model_path)
    model = tf.keras.models.load_model(str(model_path))

    logger.info("Running inference on %d test images...", len(test_df))
    y_probs = model.predict(ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = test_df["classe"].values

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["total_test_samples"] = int(len(test_df))

    misclassified_df = extract_misclassified_samples(
        test_df, y_true, y_pred, y_probs=y_probs, top_n=15
    )

    if save_artifacts:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        summary_path = RESULTS_DIR / "evaluation_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        cm_fig = plot_confusion_matrix(
            y_true, y_pred, save_path=str(RESULTS_DIR / "confusion_matrix.png")
        )
        plt.close(cm_fig)

        cm_norm_fig = plot_confusion_matrix(
            y_true,
            y_pred,
            normalize=True,
            save_path=str(RESULTS_DIR / "confusion_matrix_normalized.png"),
        )
        plt.close(cm_norm_fig)

        cols_to_save = [
            c
            for c in [
                "processed_image_path",
                "true_label",
                "pred_label",
                "true_name",
                "pred_name",
                "severity_gap",
                "confidence",
            ]
            if c in misclassified_df.columns
        ]
        misclassified_df[cols_to_save].to_csv(
            RESULTS_DIR / "misclassified_samples.csv", index=False
        )
        logger.info("Saved evaluation artifacts to %s", RESULTS_DIR)

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_probs": y_probs,
        "test_df": test_df,
        "misclassified_df": misclassified_df,
    }


if __name__ == "__main__":
    if DEFAULT_MODEL_PATH.exists() and DEFAULT_SPLIT_CSV.exists():
        output = evaluate_model_on_test_split()
        print("Real Test Evaluation Summary:")
        print(json.dumps({k: v for k, v in output["metrics"].items() if k != "per_class_report"}, indent=2))
    else:
        print("Running quick sanity check (split_metadata.csv not found locally yet)...")
        sample_true = [0, 0, 1, 2, 2, 3, 4, 1, 0, 3]
        sample_pred = [0, 1, 1, 2, 3, 3, 4, 0, 0, 2]
        m = compute_classification_metrics(sample_true, sample_pred)
        print("Sanity Check Accuracy:", m["accuracy"])