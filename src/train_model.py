
from pathlib import Path
import csv
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger
)

# ---------------- CONFIGURATION ----------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"

MANIFEST_PATH = OUTPUT_DIR / "dataset_split.csv"
CLASS_MAPPING_PATH = OUTPUT_DIR / "class_indices.csv"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

INITIAL_EPOCHS = 10
FINE_TUNE_EPOCHS = 5

SEED = 42

tf.keras.utils.set_random_seed(SEED)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# V2 output paths - original files are preserved
BEST_MODEL_PATH = MODEL_DIR / "mobilenetv2_multiplant_v2_best.keras"
TRAINING_LOG_PATH = OUTPUT_DIR / "training_log_v2.csv"
TRAINING_HISTORY_PATH = OUTPUT_DIR / "training_history_v2.json"
ACCURACY_GRAPH_PATH = OUTPUT_DIR / "training_accuracy_v2.png"
LOSS_GRAPH_PATH = OUTPUT_DIR / "training_loss_v2.png"

# ---------------- LOAD CLASS MAPPING ----------------

class_indices = {}

with open(CLASS_MAPPING_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        class_indices[row["class_name"]] = int(row["class_index"])

NUM_CLASSES = len(class_indices)

if NUM_CLASSES != 34:
    raise ValueError(f"Expected 34 classes, found {NUM_CLASSES}")

if sorted(class_indices.values()) != list(range(NUM_CLASSES)):
    raise ValueError("Class indices must be continuous from 0 to 33.")

print("Number of classes:", NUM_CLASSES)

# ---------------- LOAD DATA MANIFEST ----------------

split_data = {
    "train": {"paths": [], "labels": []},
    "validation": {"paths": [], "labels": []},
    "test": {"paths": [], "labels": []}
}

with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        split_name = row["split"]
        class_name = row["class_name"]

        if split_name not in split_data:
            raise ValueError(f"Unknown split: {split_name}")

        if class_name not in class_indices:
            raise ValueError(f"Unknown class: {class_name}")

        split_data[split_name]["paths"].append(row["filepath"])
        split_data[split_name]["labels"].append(
            class_indices[class_name]
        )

for split_name, data in split_data.items():
    if not data["paths"]:
        raise ValueError(f"No images found for {split_name}")

    print(f"{split_name}: {len(data['paths'])} images")

# ---------------- IMAGE LOADING ----------------

AUTOTUNE = tf.data.AUTOTUNE

def load_image(path, label):
    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    return image, label


def create_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=min(len(paths), 10000),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset


train_dataset = create_dataset(
    split_data["train"]["paths"],
    split_data["train"]["labels"],
    training=True
)

validation_dataset = create_dataset(
    split_data["validation"]["paths"],
    split_data["validation"]["labels"]
)

# ---------------- CLASS WEIGHTS ----------------

label_counts = np.bincount(
    split_data["train"]["labels"],
    minlength=NUM_CLASSES
)

if np.any(label_counts == 0):
    raise ValueError("At least one class has no training images.")

total_images = np.sum(label_counts)

# Square-root inverse-frequency weighting
class_weights = np.sqrt(
    total_images / (NUM_CLASSES * label_counts)
)

# Normalize weights to an average of approximately 1
class_weights = class_weights / np.mean(
    class_weights[label_counts > 0]
)

class_weight_dict = {
    index: float(weight)
    for index, weight in enumerate(class_weights)
}

print("\nClass weights:")

for class_name, index in class_indices.items():
    print(f"{class_name}: {class_weight_dict[index]:.3f}")

# ---------------- BUILD MODEL ----------------

augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10)
], name="data_augmentation")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))

# Apply augmentation to original pixel values (0–255)
x = augmentation(inputs)

# Normalize images for MobileNetV2 (-1 to 1)
x = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1
)(x)

# MobileNetV2 feature extraction
x = base_model(
    x,
    training=False
)

x = layers.GlobalAveragePooling2D()(x)

x = layers.Dropout(0.30)(x)

outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = models.Model(
    inputs=inputs,
    outputs=outputs
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- CALLBACKS ----------------

# Use the same validation-loss criterion for checkpoint
# selection and early stopping.

callbacks = [
    ModelCheckpoint(
        filepath=str(BEST_MODEL_PATH),
        monitor="val_loss",
        mode="min",
        save_best_only=True,
        verbose=1
    ),

    EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        mode="min",
        factor=0.3,
        patience=2,
        min_lr=1e-7,
        verbose=1
    ),

    CSVLogger(
        str(TRAINING_LOG_PATH),
        append=False
    )
]

# ---------------- STAGE 1: TRANSFER LEARNING ----------------

print("\nStarting Stage 1: Transfer Learning")

history_initial = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    epochs=INITIAL_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# ---------------- STAGE 2: FINE-TUNING ----------------

print("\nStarting Stage 2: Fine-Tuning")

base_model.trainable = True

# Freeze all but the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Append Stage 2 results to the same V2 log
callbacks[-1] = CSVLogger(
    str(TRAINING_LOG_PATH),
    append=True
)

history_fine = model.fit(
    train_dataset,
    validation_data=validation_dataset,
    initial_epoch=len(history_initial.epoch),
    epochs=len(history_initial.epoch) + FINE_TUNE_EPOCHS,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# ---------------- LOAD BEST MODEL ----------------

if not BEST_MODEL_PATH.exists():
    raise FileNotFoundError(
        "Best V2 model was not saved. Check the training output."
    )

best_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

print("\nBest V2 model saved at:", BEST_MODEL_PATH)

# ---------------- SAVE CLASS MAPPING ----------------

mapping_path = OUTPUT_DIR / "class_indices.json"

with open(mapping_path, "w", encoding="utf-8") as file:
    json.dump(
        class_indices,
        file,
        indent=4
    )

# ---------------- SAVE TRAINING HISTORY ----------------

history = {}

for key in history_initial.history:
    history[key] = (
        history_initial.history[key]
        + history_fine.history.get(key, [])
    )

with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as file:
    json.dump(
        history,
        file,
        indent=4
    )

# ---------------- PLOT TRAINING GRAPHS ----------------

epochs_range = range(1, len(history["accuracy"]) + 1)

plt.figure(figsize=(10, 5))

plt.plot(
    epochs_range,
    history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    epochs_range,
    history["val_accuracy"],
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MobileNetV2 V2 Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(ACCURACY_GRAPH_PATH)
plt.close()

plt.figure(figsize=(10, 5))

plt.plot(
    epochs_range,
    history["loss"],
    label="Training Loss"
)

plt.plot(
    epochs_range,
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MobileNetV2 V2 Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(LOSS_GRAPH_PATH)
plt.close()

# ---------------- COMPLETION ----------------

print("\nV2 Training completed successfully!")
print("Best model:", BEST_MODEL_PATH)
print("Training history:", TRAINING_HISTORY_PATH)
print("Training log:", TRAINING_LOG_PATH)
print("Accuracy graph:", ACCURACY_GRAPH_PATH)
print("Loss graph:", LOSS_GRAPH_PATH)
