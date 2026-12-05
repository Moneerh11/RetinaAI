import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

from src.model import build_model


# ==========================================
# 1. Paths and Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = PROJECT_ROOT / "data" / "balanced_metadata.csv"

# Unified model name with predict.py and Screening page
MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "efficientnetb0_dr.keras"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
NUM_CLASSES = 5

RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Metadata
# ==========================================

def load_metadata():

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {CSV_PATH}"
        )

    df = pd.read_csv(CSV_PATH)

    required_columns = [
        "processed_image_path",
        "classe",
        "split"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in CSV: {missing_columns}"
        )

    print("\nDataset loaded successfully.")
    print("Total records:", len(df))

    print("\nSplit distribution:")
    print(df["split"].value_counts())

    return df


# ==========================================
# 3. Prepare DataFrames
# ==========================================

def prepare_dataframe(dataframe, split_name):

    split_df = dataframe[
        dataframe["split"].astype(str).str.strip() == split_name
    ].copy()

    if split_df.empty:
        raise ValueError(
            f"{split_name} dataset is empty!"
        )

    # Resolve image paths
    def resolve_path(path):

        if pd.isna(path):
            raise ValueError(
                "An image path is missing in the metadata."
            )

        path = Path(
            str(path).replace("\\", "/")
        )

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return str(path.resolve())

    split_df["processed_image_path"] = (
        split_df["processed_image_path"].apply(resolve_path)
    )

    split_df["classe"] = split_df["classe"].astype(int)

    # Validate class labels
    if not split_df["classe"].between(0, NUM_CLASSES - 1).all():
        raise ValueError(
            "Invalid class labels. Expected labels from 0 to 4."
        )

    return split_df


# ==========================================
# 4. Validate Image Paths
# ==========================================

def validate_image_paths(dataframe):

    missing_paths = [
        path
        for path in dataframe["processed_image_path"]
        if not Path(path).is_file()
    ]

    if missing_paths:

        print("\nMissing image files:")

        for path in missing_paths[:10]:
            print(path)

        raise FileNotFoundError(
            f"{len(missing_paths)} image files were not found."
        )

    print("All image paths are valid.")


# ==========================================
# 5. Load and Resize Images
# ==========================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    # Supports PNG, JPG, and JPEG
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        IMAGE_SIZE
    )

    image = tf.cast(
        image,
        tf.float32
    )

    return image, label


# ==========================================
# 6. Create TensorFlow Datasets
# ==========================================

def create_dataset(dataframe, training=False):

    image_paths = dataframe[
        "processed_image_path"
    ].values

    labels = dataframe[
        "classe"
    ].values.astype(np.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Shuffle training data only.
    # Augmentation has already been performed
    # and saved by the preprocessing stage.

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=RANDOM_SEED
        )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


# ==========================================
# 7. Build Model
# ==========================================

def create_model():

    model = build_model(
        input_shape=(224, 224, 3),
        num_classes=NUM_CLASSES
    )

    model.summary()

    return model


# ==========================================
# 8. Training Callbacks
# ==========================================

def get_callbacks():

    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(

        filepath=str(MODEL_PATH),

        monitor="val_loss",

        save_best_only=True,

        mode="min",

        verbose=1

    )

    early_stopping_callback = tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True,

        mode="min",

        verbose=1

    )

    reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_loss",

        factor=0.2,

        patience=2,

        min_lr=1e-7,

        mode="min",

        verbose=1

    )

    return [
        checkpoint_callback,
        early_stopping_callback,
        reduce_lr_callback
    ]


# ==========================================
# 9. Evaluate Model
# ==========================================

def evaluate_model(model, test_dataset, test_df):

    print("\nEvaluating model on test data...")

    test_loss, test_accuracy = model.evaluate(
        test_dataset,
        verbose=1
    )

    print("\nTest Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    # Generate predictions
    print("\nGenerating predictions...")

    y_true = test_df["classe"].values

    y_probabilities = model.predict(
        test_dataset,
        verbose=1
    )

    y_pred = np.argmax(
        y_probabilities,
        axis=1
    )

    # Classification Report
    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2, 3, 4],
            target_names=[
                "Class 0",
                "Class 1",
                "Class 2",
                "Class 3",
                "Class 4"
            ],
            zero_division=0
        )
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3, 4]
    )

    print("\nConfusion Matrix:")
    print(cm)


# ==========================================
# 10. Main Training Function
# ==========================================

def main():

    print("\n========== RetinaAI Training ==========\n")

    # Load metadata
    df = load_metadata()

    # Prepare datasets
    train_df = prepare_dataframe(df, "train")
    val_df = prepare_dataframe(df, "validation")
    test_df = prepare_dataframe(df, "test")

    print("\nNumber of images:")
    print("Training:", len(train_df))
    print("Validation:", len(val_df))
    print("Testing:", len(test_df))

    # Show class distribution
    print("\nTraining class distribution:")
    print(train_df["classe"].value_counts().sort_index())

    # Validate image paths
    validate_image_paths(train_df)
    validate_image_paths(val_df)
    validate_image_paths(test_df)

    print("\nAll datasets are ready.")

    # Create TensorFlow datasets
    train_dataset = create_dataset(
        train_df,
        training=True
    )

    val_dataset = create_dataset(
        val_df
    )

    test_dataset = create_dataset(
        test_df
    )

    # Build model
    print("\nBuilding EfficientNetB0 model...")

    model = create_model()

    # Train model
    print("\nStarting model training...")

    history = model.fit(

        train_dataset,

        validation_data=val_dataset,

        epochs=EPOCHS,

        callbacks=get_callbacks()

    )

    # Load best saved model
    print("\nLoading the best model checkpoint...")

    best_model = tf.keras.models.load_model(
        str(MODEL_PATH)
    )

    print("Best model loaded successfully.")

    # Evaluate on test data
    evaluate_model(
        best_model,
        test_dataset,
        test_df
    )

    print("\nTraining and evaluation completed successfully.")

    print("\nBest model saved at:")
    print(MODEL_PATH)


# ==========================================
# 11. Run
# ==========================================

if __name__ == "__main__":
    main()
