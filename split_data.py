import os
import shutil
import random

random.seed(42)

source_dir = "data/raw_flat"
target_dir = "data/processed"
classes = ["with_mask", "without_mask", "incorrect_mask"]

for cls in classes:
    files = [f for f in os.listdir(os.path.join(source_dir, cls)) if os.path.isfile(os.path.join(source_dir, cls, f))]
    random.shuffle(files)

    n = len(files)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)

    train_files = files[:n_train]
    val_files = files[n_train:n_train+n_val]
    test_files = files[n_train+n_val:]

    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(target_dir, split, cls), exist_ok=True)

    for f in train_files:
        shutil.copy(os.path.join(source_dir, cls, f), os.path.join(target_dir, "train", cls, f))

    for f in val_files:
        shutil.copy(os.path.join(source_dir, cls, f), os.path.join(target_dir, "val", cls, f))

    for f in test_files:
        shutil.copy(os.path.join(source_dir, cls, f), os.path.join(target_dir, "test", cls, f))

print("Done")
