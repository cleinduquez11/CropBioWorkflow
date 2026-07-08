import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape

INPUT_TIF =  r"C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\Output\merged_orthomosaic.tif"
OUTPUT_GPKG = r'C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\Output\merged_orthomosaic.gpkg'

with rasterio.open(INPUT_TIF) as src:

    mask = src.read(1)
    transform = src.transform

    polygons = []

    for geom, value in shapes(mask, transform=transform):

        # Skip background
        if value == 0:
            continue

        polygons.append(shape(geom))

gdf = gpd.GeoDataFrame(
    geometry=polygons,
    crs=src.crs
)

gdf.to_file(
    OUTPUT_GPKG,
    driver="GPKG"
)

print("Done.")