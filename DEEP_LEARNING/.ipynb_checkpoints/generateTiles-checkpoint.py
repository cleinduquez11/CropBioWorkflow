# Generate the Tiles from the Large tiff file
import os
import rasterio
from rasterio.windows import Window
from PIL import Image

input_tile_layer = r"C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\requirements\cropped_final.tif"

tiles_dir = "tiles"

os.makedirs(tiles_dir, exist_ok=True)

TILE_SIZE = 1024

with rasterio.open(input_tile_layer) as src:

    idx = 0

    for y in range(0, src.height, TILE_SIZE):

        for x in range(0, src.width, TILE_SIZE):

            img = src.read(
                [1,2,3],
                window=Window(
                    x,
                    y,
                    min(TILE_SIZE, src.width-x),
                    min(TILE_SIZE, src.height-y)
                )
            )

            img = img.transpose(1,2,0)

            Image.fromarray(img.astype("uint8")).save(
                f"{tiles_dir}/{idx:06d}.png"
            )

            idx += 1