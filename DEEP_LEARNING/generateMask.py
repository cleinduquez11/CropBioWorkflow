# Generate the Masks from the Large mask file
import os
import rasterio
from rasterio.windows import Window
from PIL import Image
import numpy as np

input_mask_layer = r"C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\requirements\mask_final.tif"

mask_dir = "masks"



os.makedirs(mask_dir, exist_ok=True)

TILE_SIZE = 1024

with rasterio.open(input_mask_layer) as src:

    idx = 0

    for y in range(0, src.height, TILE_SIZE):
        for x in range(0, src.width, TILE_SIZE):

            window = Window(
                x,
                y,
                min(TILE_SIZE, src.width - x),
                min(TILE_SIZE, src.height - y)
            )

            mask = src.read(
                1,
                window=window
            )

            # Optional: convert any non-zero value to 255
            mask = np.where(mask > 0, 255, 0).astype(np.uint8)

            # Pad edge tiles to 512x512
            padded = np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.uint8)
            padded[:mask.shape[0], :mask.shape[1]] = mask

            Image.fromarray(padded).save(
                f"{mask_dir}/{idx:06d}.png"
            )

            idx += 1

print(f"Saved {idx} mask tiles")