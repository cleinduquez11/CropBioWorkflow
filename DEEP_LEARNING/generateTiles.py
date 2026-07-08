import os

import rasterio
from rasterio.windows import Window
from PIL import Image
from joblib import Parallel, delayed

# ==========================================================
# CONFIG
# ==========================================================

input_tile_layer = r"C:\Users\User\Desktop\CropBioDataset\2026_drone_utm.tif"

tiles_dir = "inference_tiles"

os.makedirs(tiles_dir, exist_ok=True)

TILE_SIZE = 1024

# Number of CPU cores (-1 = use all)
N_JOBS = -1

# ==========================================================
# CREATE TILE LIST
# ==========================================================

with rasterio.open(input_tile_layer) as src:

    width = src.width
    height = src.height

tile_jobs = []

idx = 0

for y in range(0, height, TILE_SIZE):

    for x in range(0, width, TILE_SIZE):

        tile_jobs.append((idx, x, y))

        idx += 1

print(f"Total tiles: {len(tile_jobs)}")

# ==========================================================
# WORKER
# ==========================================================

def save_tile(idx, x, y):

    with rasterio.open(input_tile_layer) as src:

        window = Window(
            x,
            y,
            min(TILE_SIZE, src.width - x),
            min(TILE_SIZE, src.height - y),
        )

        img = src.read([1, 2, 3], window=window)

    img = img.transpose(1, 2, 0)

    Image.fromarray(img.astype("uint8")).save(
        os.path.join(tiles_dir, f"{idx:06d}.png")
    )

# ==========================================================
# PARALLEL PROCESSING
# ==========================================================

Parallel(
    n_jobs=N_JOBS,
    backend="threading",
    verbose=10,
)(
    delayed(save_tile)(idx, x, y)
    for idx, x, y in tile_jobs
)

print("Done!")