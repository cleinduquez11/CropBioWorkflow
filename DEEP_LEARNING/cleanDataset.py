# Clean all data set, remove tiles that dont have mask values 

import os
import shutil
import random
import cv2
import numpy as np

# =====================================================
# CONFIG
# =====================================================


INPUT_MASK_DIR = "masks"
INPUT_IMAGE_DIR = "tiles"

OUTPUT_MASK_DIR = "masks_clean"
OUTPUT_IMAGE_DIR = "tiles_clean"

# Remove this fraction of empty masks
REMOVE_PERCENT = 0.90

# Reproducible random selection
RANDOM_SEED = 42

# =====================================================

random.seed(RANDOM_SEED)

os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)
os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)

# -----------------------------------------------------
# Find all PNG files
# -----------------------------------------------------

mask_files = sorted([
    f for f in os.listdir(INPUT_MASK_DIR)
    if f.lower().endswith(".png")
])

print(f"Found {len(mask_files)} mask files.\n")

all_zero_masks = []

# -----------------------------------------------------
# Detect empty masks (all pixels == 0)
# -----------------------------------------------------

for filename in mask_files:

    path = os.path.join(INPUT_MASK_DIR, filename)

    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if mask is None:
        print(f"Could not read {filename}")
        continue

    # Works for grayscale or RGB masks
    if np.all(mask == 0):
        all_zero_masks.append(filename)

print("=" * 60)
print(f"Total masks       : {len(mask_files)}")
print(f"All-zero masks    : {len(all_zero_masks)}")

# -----------------------------------------------------
# Randomly choose empty masks to discard
# -----------------------------------------------------

num_remove = int(len(all_zero_masks) * REMOVE_PERCENT)

discard_masks = set(random.sample(all_zero_masks, num_remove))

print(f"Discarding {len(discard_masks)} empty masks.")
print(f"Keeping {len(all_zero_masks) - len(discard_masks)} empty masks.\n")

# -----------------------------------------------------
# Copy remaining dataset
# -----------------------------------------------------

copied_masks = 0
copied_images = 0
missing_images = 0

for filename in mask_files:

    if filename in discard_masks:
        continue

    # Copy mask
    shutil.copy2(
        os.path.join(INPUT_MASK_DIR, filename),
        os.path.join(OUTPUT_MASK_DIR, filename)
    )
    copied_masks += 1

    # Copy corresponding image
    src_img = os.path.join(INPUT_IMAGE_DIR, filename)

    if os.path.exists(src_img):
        shutil.copy2(
            src_img,
            os.path.join(OUTPUT_IMAGE_DIR, filename)
        )
        copied_images += 1
    else:
        missing_images += 1
        print(f"Missing matching image: {filename}")

# -----------------------------------------------------
# Summary
# -----------------------------------------------------

print("\n" + "=" * 60)
print("Finished!")
print(f"Original masks           : {len(mask_files)}")
print(f"Original empty masks     : {len(all_zero_masks)}")
print(f"Empty masks discarded    : {len(discard_masks)}")
print(f"Masks copied             : {copied_masks}")
print(f"Images copied            : {copied_images}")
print(f"Missing matching images  : {missing_images}")
print(f"Empty masks kept         : {len(all_zero_masks) - len(discard_masks)}")