# Prepare data based on a level (70, 20, 10) Training, Validating and Test

import os
import random
import shutil

# Original dataset
IMAGES_DIR = "tiles_clean"
MASKS_DIR = "masks_clean"

# Output dataset structure
TRAIN_IMAGES_DIR = "dataset/train/images"
TRAIN_MASKS_DIR = "dataset/train/masks"

VAL_IMAGES_DIR = "dataset/val/images"
VAL_MASKS_DIR = "dataset/val/masks"

TEST_IMAGES_DIR = "dataset/test/images"
TEST_MASKS_DIR = "dataset/test/masks"

# Create directories
for d in [
    TRAIN_IMAGES_DIR,
    TRAIN_MASKS_DIR,
    VAL_IMAGES_DIR,
    VAL_MASKS_DIR,
    TEST_IMAGES_DIR,
    TEST_MASKS_DIR,
]:
    os.makedirs(d, exist_ok=True)

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

# Get all image files
image_files = [
    f for f in os.listdir(IMAGES_DIR)
    if f.lower().endswith(VALID_EXTENSIONS)
]

total_files = len(image_files)

if total_files == 0:
    raise ValueError(f"No files found in {IMAGES_DIR}")

# Reproducible split
random.seed(42)
random.shuffle(image_files)

# 70/20/10 split
val_count = int(total_files * 0.20)
test_count = int(total_files * 0.10)

val_files = set(image_files[:val_count])
test_files = set(image_files[val_count:val_count + test_count])

train_files = set(image_files) - val_files - test_files

print(f"Total files : {total_files}")
print(f"Train files : {len(train_files)}")
print(f"Val files   : {len(val_files)}")
print(f"Test files  : {len(test_files)}")

def copy_pairs(file_list, image_dest, mask_dest):

    copied = 0

    for filename in file_list:

        image_src = os.path.join(IMAGES_DIR, filename)
        mask_src = os.path.join(MASKS_DIR, filename)

        if not os.path.exists(mask_src):
            print(f"WARNING: Missing mask for {filename}")
            continue

        shutil.copy2(
            image_src,
            os.path.join(image_dest, filename)
        )

        shutil.copy2(
            mask_src,
            os.path.join(mask_dest, filename)
        )

        copied += 1

    return copied

train_copied = copy_pairs(
    train_files,
    TRAIN_IMAGES_DIR,
    TRAIN_MASKS_DIR
)

val_copied = copy_pairs(
    val_files,
    VAL_IMAGES_DIR,
    VAL_MASKS_DIR
)

test_copied = copy_pairs(
    test_files,
    TEST_IMAGES_DIR,
    TEST_MASKS_DIR
)

print("\nDataset split complete!")
print(f"Train pairs copied : {train_copied}")
print(f"Val pairs copied   : {val_copied}")
print(f"Test pairs copied  : {test_copied}")