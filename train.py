import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from src.model import build_model


# ==========================================
# 1. Paths and Configuration
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent

CSV_PATH = PROJECT_ROOT / "data" / "split_metadata.csv"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "efficientnetb0_dr_augmented_final_v2.keras"
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 20
NUM_CLASSES = 5

RANDOM_SEED = 42

tf.keras.utils.set_random_seed(RANDOM_SEED)

# Create models directory if it does not exist
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. Load Metadata
# ==========================================

df = pd.read_csv(CSV_PATH)

print("\nDataset loaded successfully.")
print("Total images:", len(df))

print("\nSplit distribution:")
print(df["split"].value_counts())


# ==========================================
# 3. Prepare DataFrames
# ==========================================

def prepare_dataframe(dataframe, split_name):

    split_df = dataframe[
        dataframe["split"] == split_name
    ].copy()

    split_df["processed_image_path"] = split_df[
        "processed_image_path"
    ].apply(
        lambda path: str(
            PROJECT_ROOT / Path(str(path).replace("\\", "/"))
        )
    )

    split_df["classe"] = split_df["classe"].astype(int)

    return split_df


train_df = prepare_dataframe(df, "train")
val_df = prepare_dataframe(df, "validation")
test_df = prepare_dataframe(df, "test")

# التأكد من أن جميع مجموعات البيانات تحتوي على صور

assert len(train_df) > 0, "Training dataset is empty!"
assert len(val_df) > 0, "Validation dataset is empty!"
assert len(test_df) > 0, "Test dataset is empty!"

print("\nAll datasets loaded successfully!")


print("\nNumber of images:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))


# ==========================================
# 4. Load and Resize Images
# ==========================================

def load_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_png(
        image,
        channels=3
    )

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
# 5. Data Augmentation
# ==========================================

data_augmentation = tf.keras.Sequential([

    tf.keras.layers.RandomFlip(
        "horizontal"
    ),

    tf.keras.layers.RandomRotation(
        factor=0.08
    ),

    tf.keras.layers.RandomZoom(
        height_factor=0.1,
        width_factor=0.1
    ),

    tf.keras.layers.RandomContrast(
        factor=0.15
    )

])


def augment_image(image, label):

    image = data_augmentation(
        image,
        training=True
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
    ].values

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if training:

        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=RANDOM_SEED
        )

        dataset = dataset.map(
            augment_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(
        BATCH_SIZE
    )

    dataset = dataset.prefetch(
        tf.data.AUTOTUNE
    )

    return dataset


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


# ==========================================
# 7. Calculate Class Weights
# ==========================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df["classe"]),
    y=train_df["classe"]
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(
        np.unique(train_df["classe"]),
        class_weights
    )
}

print("\nClass weights:")
print(class_weights)


# ==========================================
# 8. Build Model
# ==========================================

model = build_model(
    input_shape=(224, 224, 3),
    num_classes=NUM_CLASSES
)

model.summary()


# ==========================================
# 9. Training Callbacks
# ==========================================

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


# ==========================================
# 10. Train Model
# ==========================================

history = model.fit(

    train_dataset,

    validation_data=val_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        checkpoint_callback,
        early_stopping_callback,
        reduce_lr_callback
    ]

)


# ==========================================
# 11. Load Best Model
# ==========================================

print("\nLoading the best model checkpoint...")

best_model = tf.keras.models.load_model(
    str(MODEL_PATH)
)

print("Best model loaded successfully.")


# ==========================================
# 12. Evaluate on Test Dataset
# ==========================================

print("\nEvaluating model on test data...")

test_loss, test_accuracy = best_model.evaluate(
    test_dataset,
    verbose=1
)

print("\nTest Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")


# ==========================================
# 13. Predictions
# ==========================================

print("\nGenerating predictions...")

y_true = test_df["classe"].values

y_probabilities = best_model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(
    y_probabilities,
    axis=1
)


# ==========================================
# 14. Classification Report
# ==========================================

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


# ==========================================
# 15. Confusion Matrix
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 16. Finish
# ==========================================

print("\nTraining and evaluation completed successfully.")

print("\nBest model saved at:")
print(MODEL_PATH)
