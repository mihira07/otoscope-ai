
from pathlib import Path
import random
import shutil

SOURCE = Path(r"C:\otoscope-ai\datasets\Otoscopic_Data")
DEST = Path(r"C:\otoscope-ai\datasets\Otoscopic_Data_Split")

CLASSES = [
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal",
]

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SEED = 42

if not SOURCE.exists():
    raise FileNotFoundError(f"Dataset not found: {SOURCE}")

if DEST.exists():
    raise FileExistsError(
        f"{DEST} already exists. Rename or remove it "
        "after checking its contents before running again."
    )

random.seed(SEED)

# Verify all class folders before copying anything
for class_name in CLASSES:
    folder = SOURCE / class_name
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing class folder: {folder}")

# Create output folders
for split in ["train", "val", "test"]:
    for class_name in CLASSES:
        (DEST / split / class_name).mkdir(
            parents=True, exist_ok=True
        )

total = 0

print("\nDATASET SPLITTING RESULTS")
print("-" * 65)

for class_name in CLASSES:
    source_folder = SOURCE / class_name

    images = [
        p for p in source_folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]

    images.sort()
    random.shuffle(images)

    n = len(images)

    train_count = int(n * 0.70)
    val_count = int(n * 0.15)

    train_images = images[:train_count]
    val_images = images[train_count:train_count + val_count]
    test_images = images[train_count + val_count:]

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }

    for split_name, split_images in splits.items():
        target = DEST / split_name / class_name

        for image_path in split_images:
            shutil.copy2(image_path, target / image_path.name)

    print(
        f"{class_name:25} "
        f"Train: {len(train_images):3} | "
        f"Val: {len(val_images):3} | "
        f"Test: {len(test_images):3}"
    )

    total += n

print("-" * 65)
print(f"TOTAL SOURCE IMAGES: {total}")
print(f"OUTPUT DIRECTORY: {DEST}")
print("\nDataset preparation completed successfully!")
print("Split: 70% training, 15% validation, 15% testing")
print("Random seed:", SEED)
