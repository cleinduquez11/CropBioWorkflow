# Tile to Mosaic (GDAL Streaming Version)

import os
import glob

from rasterio.enums import Resampling

try:
    from osgeo import gdal
    GDAL_AVAILABLE = True
except ImportError:
    GDAL_AVAILABLE = False

# ======================================================
# CONFIG
# ======================================================

TILES_DIR = r"predictions"

OUTPUT_DIR = "Output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_TIF = os.path.join(
    OUTPUT_DIR,
    "merged_orthomosaic.tif"
)

VRT_FILE = os.path.join(
    OUTPUT_DIR,
    "merged_orthomosaic.vrt"
)

COMPRESSION = "LZW"

# ======================================================
# CHECK GDAL
# ======================================================

if not GDAL_AVAILABLE:
    raise ImportError(
        "GDAL (osgeo) is required for this script.\n"
        "Install it with:\n"
        "conda install -c conda-forge gdal"
    )

# ======================================================
# FIND TILES
# ======================================================

tile_files = sorted(
    glob.glob(os.path.join(TILES_DIR, "*.tif"))
)

if len(tile_files) == 0:
    raise RuntimeError("No prediction tiles found.")

print("=" * 60)
print("GDAL MOSAIC")
print("=" * 60)

print(f"Found {len(tile_files):,} tiles")

# ======================================================
# ENABLE MULTITHREADING
# ======================================================

gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS")
gdal.SetConfigOption("GDAL_CACHEMAX", "4096")   # 4 GB cache (adjust if needed)

# ======================================================
# BUILD VRT
# ======================================================

print("\nBuilding Virtual Raster (VRT)...")

vrt = gdal.BuildVRT(
    VRT_FILE,
    tile_files
)

if vrt is None:
    raise RuntimeError("Failed to build VRT.")

vrt = None

print("✓ VRT created")

# ======================================================
# TRANSLATE TO GEOTIFF
# ======================================================

print("\nCreating GeoTIFF...")

translate_options = gdal.TranslateOptions(

    creationOptions=[

        f"COMPRESS={COMPRESSION}",
        "TILED=YES",
        "BLOCKXSIZE=512",
        "BLOCKYSIZE=512",
        "BIGTIFF=IF_SAFER"

    ]
)

result = gdal.Translate(
    OUTPUT_TIF,
    VRT_FILE,
    options=translate_options
)

if result is None:
    raise RuntimeError("Failed to create GeoTIFF.")

result = None

print("✓ GeoTIFF created")

# ======================================================
# BUILD PYRAMIDS
# ======================================================

print("\nBuilding pyramids...")

ds = gdal.Open(
    OUTPUT_TIF,
    gdal.GA_Update
)

ds.BuildOverviews(
    "AVERAGE",
    [2, 4, 8, 16, 32, 64]
)

print("✓ Pyramids built")

# ======================================================
# COMPUTE STATISTICS
# ======================================================

print("\nComputing statistics...")

for i in range(1, ds.RasterCount + 1):

    band = ds.GetRasterBand(i)

    band.ComputeStatistics(False)

print("✓ Statistics computed")

ds = None

# ======================================================
# OPTIONAL CLEANUP
# ======================================================

# Uncomment if you don't want to keep the VRT
# os.remove(VRT_FILE)

# ======================================================
# DONE
# ======================================================

print("\n" + "=" * 60)
print("Done.")
print("=" * 60)
print("Output :", OUTPUT_TIF)
print("VRT    :", VRT_FILE)