import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------- PROJECT PATHS ----------------

ROOT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT_DIR / "models" / "mobilenetv2_multiplant_v2_best.keras"
CSV_PATH = ROOT_DIR / "outputs" / "dataset_split.csv"
CLASS_PATH = ROOT_DIR / "outputs" / "class_indices.json"
OUTPUT_DIR = ROOT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 16

# ---------------- LOAD CLASS MAPPING ----------------

with open(CLASS_PATH, "r") as file:
    class_indices = json.load(file)

class_names = [
    name for name, index in
    sorted(class_indices.items(), key=lambda item: item[1])
]

num_classes = len(class_names)

print(f"Number of classes: {num_classes}")

# ---------------- LOAD TEST DATA ----------------

df = pd.read_csv(CSV_PATH)

required_columns = {"filepath", "class_name", "split"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"CSV must contain these columns: {required_columns}"
    )

test_df = df[df["split"] == "test"].copy()

if test_df.empty:
    raise ValueError("No test images found in dataset_split.csv")

test_df["label"] = test_df["class_name"].map(class_indices)

if test_df["label"].isna().any():
    raise ValueError("Some class names are missing from class_indices.json")

test_df["label"] = test_df["label"].astype(int)

missing_files = [
    path for path in test_df["filepath"]
    if not Path(path).is_file()
]

if missing_files:
    raise FileNotFoundError(
        f"{len(missing_files)} test image files are missing. "
        f"Example: {missing_files[0]}"
    )

print(f"Test images: {len(test_df)}")

# ---------------- IMAGE PREPROCESSING ----------------

def load_image(filepath, label):
    image = tf.io.read_file(filepath)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    return image, label


test_dataset = tf.data.Dataset.from_tensor_slices(
    (
        test_df["filepath"].values,
        test_df["label"].values
    )
)

test_dataset = test_dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_dataset = test_dataset.batch(BATCH_SIZE).prefetch(
    tf.data.AUTOTUNE
)

# ---------------- LOAD TRAINED MODEL ----------------

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

if model.output_shape[-1] != num_classes:
    raise ValueError(
        f"Model has {model.output_shape[-1]} outputs, "
        f"but class mapping has {num_classes} classes."
    )

print("Model loaded successfully.")

# ---------------- MODEL PREDICTION ----------------

print("\nEvaluating test dataset...")

predictions = model.predict(
    test_dataset,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)
y_true = test_df["label"].to_numpy()

# ---------------- EVALUATION METRICS ----------------

accuracy = accuracy_score(y_true, y_pred)

precision_macro = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

recall_macro = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

f1_macro = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)

precision_weighted = precision_score(
    y_true, y_pred, average="weighted", zero_division=0
)

recall_weighted = recall_score(
    y_true, y_pred, average="weighted", zero_division=0
)

f1_weighted = f1_score(
    y_true, y_pred, average="weighted", zero_division=0
)

metrics = {
    "test_images": int(len(y_true)),
    "number_of_classes": int(num_classes),
    "accuracy": float(accuracy),
    "macro_precision": float(precision_macro),
    "macro_recall": float(recall_macro),
    "macro_f1_score": float(f1_macro),
    "weighted_precision": float(precision_weighted),
    "weighted_recall": float(recall_weighted),
    "weighted_f1_score": float(f1_weighted)
}

with open(OUTPUT_DIR / "evaluation_metrics_v2.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\n========== TEST RESULTS ==========")
print(f"Test Images:          {len(y_true)}")
print(f"Accuracy:             {accuracy * 100:.2f}%")
print(f"Macro Precision:      {precision_macro * 100:.2f}%")
print(f"Macro Recall:         {recall_macro * 100:.2f}%")
print(f"Macro F1-score:       {f1_macro * 100:.2f}%")
print(f"Weighted Precision:   {precision_weighted * 100:.2f}%")
print(f"Weighted Recall:      {recall_weighted * 100:.2f}%")
print(f"Weighted F1-score:    {f1_weighted * 100:.2f}%")

# ---------------- CLASSIFICATION REPORT ----------------

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(num_classes)),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    OUTPUT_DIR / "classification_report_v2.csv"
)

print("\nClassification report saved.")

# ---------------- CONFUSION MATRIX ----------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(num_classes))
)

plt.figure(figsize=(24, 20))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Multi-Plant Disease Detection - Confusion Matrix")
plt.colorbar()

positions = np.arange(num_classes)

plt.xticks(
    positions,
    class_names,
    rotation=90,
    fontsize=7
)

plt.yticks(
    positions,
    class_names,
    fontsize=7
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix_v2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------------- CLASS F1-SCORE GRAPH ----------------

class_f1 = [
    report[name]["f1-score"]
    for name in class_names
]

plt.figure(figsize=(16, 9))

plt.bar(range(num_classes), class_f1)

plt.xticks(
    range(num_classes),
    class_names,
    rotation=90,
    fontsize=8
)

plt.ylabel("F1-score")
plt.xlabel("Disease Classes")
plt.title("F1-score for Each Plant Disease Class")
plt.ylim(0, 1.05)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_f1_scores_v2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------------- PRECISION, RECALL AND F1 GRAPH ----------------

class_precision = [
    report[name]["precision"]
    for name in class_names
]

class_recall = [
    report[name]["recall"]
    for name in class_names
]

x = np.arange(num_classes)
width = 0.25

plt.figure(figsize=(18, 9))

plt.bar(x - width, class_precision, width, label="Precision")
plt.bar(x, class_recall, width, label="Recall")
plt.bar(x + width, class_f1, width, label="F1-score")

plt.xticks(
    x,
    class_names,
    rotation=90,
    fontsize=8
)

plt.ylabel("Score")
plt.xlabel("Disease Classes")
plt.title("Precision, Recall and F1-score by Class")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_metrics_v2.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ---------------- SAVE IMAGE-LEVEL PREDICTIONS ----------------

results_df = test_df[["filepath", "class_name"]].copy()

results_df["predicted_class"] = [
    class_names[index] for index in y_pred
]

results_df["confidence"] = np.max(
    predictions, axis=1
)

results_df["correct_prediction"] = (
    results_df["class_name"] == results_df["predicted_class"]
)

results_df.to_csv(
    OUTPUT_DIR / "test_predictions_v2.csv",
    index=False
)

# ---------------- COMPLETION ----------------

print("\n========== EVALUATION COMPLETED ==========")

print("\nGenerated files:")

for filename in [
    "evaluation_metrics_v2.json",
    "classification_report_v2.csv",
    "confusion_matrix_v2.png",
    "class_f1_scores_v2.png",
    "class_metrics_v2.png",
    "test_predictions_v2.csv"
]:
    print(f"outputs/{filename}")

print("\nModel evaluation completed successfully.")

