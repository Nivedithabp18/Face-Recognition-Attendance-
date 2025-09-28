import os
import shutil
import random
from pathlib import Path

RAW_DATASET_DIR = Path("dataset/raw/face_recognition_dataset_10/Original Images")
PROCESSED_DIR = Path("dataset/processed")
TRAIN_DIR = PROCESSED_DIR / "train"
TEST_DIR = PROCESSED_DIR / "test"
TRAIN_RATIO = 0.8

def prepare_dataset():
    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TEST_DIR.mkdir(parents=True, exist_ok=True)

    for person_dir in RAW_DATASET_DIR.iterdir():
        if not person_dir.is_dir():
            continue

        label = person_dir.name
        images = list(person_dir.glob("*.*"))
        random.shuffle(images)
        split_idx = int(len(images) * TRAIN_RATIO)
        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        (TRAIN_DIR / label).mkdir(parents=True, exist_ok=True)
        (TEST_DIR / label).mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy(img, TRAIN_DIR / label / img.name)
        for img in test_imgs:
            shutil.copy(img, TEST_DIR / label / img.name)

        print(f"[INFO] {label}: {len(train_imgs)} train, {len(test_imgs)} test")

    print(f"[INFO] Dataset prepared in {PROCESSED_DIR}")

if __name__ == "__main__":
    prepare_dataset()
