import os

import rasterio
from rasterio.windows import Window

# ==========================================================
# CONFIG
# ==========================================================

input_tile_layer = r"C:\Users\User\Desktop\CropBioDataset\2026_drone_utm.tif"

tiles_dir = "inference_tiles"

os.makedirs(tiles_dir, exist_ok=True)

TILE_SIZE = 512

COMPRESSION = "lzw"

# ==========================================================
# GENERATE TILES
# ==========================================================

with rasterio.open(input_tile_layer) as src:

    width = src.width
    height = src.height

    total_tiles = (
        ((width + TILE_SIZE - 1) // TILE_SIZE)
        * ((height + TILE_SIZE - 1) // TILE_SIZE)
    )

    print(f"Total tiles: {total_tiles}")

    idx = 0

    for y in range(0, height, TILE_SIZE):

        for x in range(0, width, TILE_SIZE):

            window = Window(
                x,
                y,
                min(TILE_SIZE, width - x),
                min(TILE_SIZE, height - y),
            )

            # Read RGB bands
            img = src.read([1, 2, 3], window=window)

            # Compute transform for this tile
            transform = rasterio.windows.transform(
                window,
                src.transform
            )

            # Create output profile
            profile = {
                "driver": "GTiff",
                "height": img.shape[1],
                "width": img.shape[2],
                "count": img.shape[0],
                "dtype": img.dtype,
                "crs": src.crs,
                "transform": transform,
                "compress": COMPRESSION,
            }

            output_file = os.path.join(
                tiles_dir,
                f"{idx:06d}.tif"
            )

            with rasterio.open(output_file, "w", **profile) as dst:
                dst.write(img)

            idx += 1

            if idx % 25 == 0 or idx == total_tiles:
                print(
                    f"Generated {idx}/{total_tiles} tiles "
                    f"({100 * idx / total_tiles:.1f}%)"
                )

print("Done!")