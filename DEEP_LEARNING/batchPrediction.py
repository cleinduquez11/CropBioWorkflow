# Run batch inference, this time use the model to predict a larger area


import os
import glob

import numpy as np
import rasterio
import torch
import torch.nn.functional as F

from PIL import Image
from tqdm import tqdm

from transformers import (
    SegformerForSemanticSegmentation,
    SegformerImageProcessor,
)

# =====================================================
# CONFIG
# =====================================================

MODEL_PATH = "segformer_field_model"

INPUT_FOLDER = r"C:\Users\User\Desktop\DeepLearning\2026_dataset\Raster_Tiles\512x512\tiles"

OUTPUT_FOLDER = r"C:\Users\User\Desktop\DeepLearning\2026_dataset\predictions"

BATCH_SIZE = 32          # Try 32 if you have enough GPU memory

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================================
# LOAD MODEL
# =====================================================

processor = SegformerImageProcessor.from_pretrained(MODEL_PATH)

model = SegformerForSemanticSegmentation.from_pretrained(MODEL_PATH)

model.to(DEVICE)
model.eval()

# =====================================================
# FIND FILES
# =====================================================

image_files = sorted(
    glob.glob(os.path.join(INPUT_FOLDER, "*.tif")) +
    glob.glob(os.path.join(INPUT_FOLDER, "*.tiff"))
)

print(f"Found {len(image_files)} tiles.")
print(f"Using batch size = {BATCH_SIZE}")
print(f"Using device = {DEVICE}")

# =====================================================
# INFERENCE
# =====================================================

with torch.no_grad():

    for start in tqdm(range(0, len(image_files), BATCH_SIZE), desc="Batches"):

        batch_files = image_files[start:start+BATCH_SIZE]

        images = []
        profiles = []

        # -----------------------
        # Read images
        # -----------------------

        for path in batch_files:

            with rasterio.open(path) as src:

                profiles.append(src.profile.copy())

                img = src.read([1, 2, 3])

            img = np.transpose(img, (1, 2, 0))

            if img.dtype != np.uint8:

                img = img.astype(np.float32)

                p2 = np.percentile(img, 2)
                p98 = np.percentile(img, 98)

                img = np.clip(
                    (img - p2) / (p98 - p2 + 1e-6),
                    0,
                    1
                )

                img = (img * 255).astype(np.uint8)

            images.append(Image.fromarray(img))

        # -----------------------
        # Batch preprocess
        # -----------------------

        inputs = processor(
            images=images,
            return_tensors="pt"
        )

        pixel_values = inputs["pixel_values"].to(DEVICE)

        # -----------------------
        # Forward pass
        # -----------------------

        outputs = model(pixel_values)

        logits = F.interpolate(
            outputs.logits,
            size=(512, 512),
            mode="bilinear",
            align_corners=False
        )

        predictions = torch.argmax(
            logits,
            dim=1
        ).cpu().numpy().astype(np.uint8)

        # -----------------------
        # Save predictions
        # -----------------------

        for pred, profile, path in zip(
            predictions,
            profiles,
            batch_files
        ):

            profile.update(
                count=1,
                dtype=rasterio.uint8,
                compress="lzw",
                nodata=0
            )

            output_path = os.path.join(
                OUTPUT_FOLDER,
                os.path.basename(path)
            )

            with rasterio.open(
                output_path,
                "w",
                **profile
            ) as dst:

                dst.write(pred, 1)

print("\nDone!")
print(f"Predictions saved to:\n{OUTPUT_FOLDER}")