
from pathlib import Path
import csv
from collections import Counter
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class_files = {}

for class_dir in sorted(DATASET_DIR.iterdir()):
    if not class_dir.is_dir():
        continue

    images = sorted(
        path for path in class_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if images:
        class_files[class_dir.name] = images

if len(class_files) != 34:
    raise ValueError(
        f"Expected 34 classes, but found {len(class_files)}."
    )

all_paths = []
all_labels = []

print("\nDataset class counts:")

for class_name, images in class_files.items():
    if len(images) < 10:
        raise ValueError(f"Not enough images in {class_name}")

    print(f"{class_name}: {len(images)}")
    all_paths.extend(str(path) for path in images)
    all_labels.extend([class_name] * len(images))

train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    all_paths,
    all_labels,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=all_labels
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=temp_labels
)

rows = []

for split_name, paths, labels in [
    ("train", train_paths, train_labels),
    ("validation", val_paths, val_labels),
    ("test", test_paths, test_labels)
]:
    for path, label in zip(paths, labels):
        rows.append({
            "filepath": path,
            "class_name": label,
            "split": split_name
        })

csv_path = OUTPUT_DIR / "dataset_split.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["filepath", "class_name", "split"]
    )
    writer.writeheader()
    writer.writerows(rows)

class_names = sorted(class_files.keys())
class_indices = {
    class_name: index
    for index, class_name in enumerate(class_names)
}

index_path = OUTPUT_DIR / "class_indices.csv"

with open(index_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["class_name", "class_index"])

    for class_name, index in class_indices.items():
        writer.writerow([class_name, index])

print("\nDataset split completed!")
print(f"Total images: {len(rows)}")
print(f"Training images: {len(train_paths)}")
print(f"Validation images: {len(val_paths)}")
print(f"Testing images: {len(test_paths)}")
print(f"Classes: {len(class_names)}")
print(f"\nManifest saved at: {csv_path}")
print(f"Class mapping saved at: {index_path}")

print("\nClass distribution by split:")

for split_name in ["train", "validation", "test"]:
    split_labels = [
        row["class_name"]
        for row in rows
        if row["split"] == split_name
    ]

    print(f"\n{split_name.upper()}:")

    for class_name, count in sorted(Counter(split_labels).items()):
        print(f"  {class_name}: {count}")
