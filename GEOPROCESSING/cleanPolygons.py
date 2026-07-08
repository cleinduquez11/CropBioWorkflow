import os
import geopandas as gpd
from tqdm import tqdm

try:
    from shapely import make_valid
except Exception:
    make_valid = None

from shapely.geometry import MultiPolygon


# =====================================================
# INPUTS
# =====================================================

INPUT_GPKG = r"C:\Users\alexg\Desktop\CropBioWorkFlow\merged_orthomosaic.gpkg"
INPUT_LAYER = "merged_orthomosaic"

OUTPUT_GPKG = r"C:\Users\alexg\Desktop\CropBioWorkFlow\GEOPROCESSING\merged_orthomosaic_cleaned_6.gpkg"
OUTPUT_LAYER = "cleaned_field_plots"


# =====================================================
# CLEANING SETTINGS
# EPSG:32651 means units are meters
# =====================================================

# OPENING_OFFSET_M = 0.30
# FINAL_INSET_M = 0.03
# SMOOTH_M = 0.05
# MIN_AREA_M2 = 5.0
# SIMPLIFY_TOLERANCE_M = 0.03


OPENING_OFFSET_M = 3
FINAL_INSET_M = 0.12
SMOOTH_M = 0.1
MIN_AREA_M2 = 20.0
SIMPLIFY_TOLERANCE_M = 0.05



# =====================================================
# HELPER FUNCTIONS
# =====================================================

def safe_remove(path):
    if os.path.exists(path):
        os.remove(path)


def fix_geometry(geom):
    if geom is None or geom.is_empty:
        return None

    if not geom.is_valid:
        if make_valid is not None:
            geom = make_valid(geom)
        else:
            geom = geom.buffer(0)

    if geom is None or geom.is_empty:
        return None

    return geom


def keep_polygon_parts(geom):
    if geom is None or geom.is_empty:
        return None

    if geom.geom_type in ["Polygon", "MultiPolygon"]:
        return geom

    if geom.geom_type == "GeometryCollection":
        polys = []

        for part in geom.geoms:
            if part.geom_type == "Polygon":
                polys.append(part)
            elif part.geom_type == "MultiPolygon":
                polys.extend(list(part.geoms))

        if len(polys) == 0:
            return None

        return MultiPolygon(polys)

    return None


def clean_one_geometry(geom):
    geom = fix_geometry(geom)
    geom = keep_polygon_parts(geom)

    if geom is None or geom.is_empty:
        return None

    if SIMPLIFY_TOLERANCE_M > 0:
        geom = geom.simplify(
            SIMPLIFY_TOLERANCE_M,
            preserve_topology=True
        )

    # Remove narrow connectors
    geom = geom.buffer(
        -OPENING_OFFSET_M,
        join_style=1
    )

    geom = keep_polygon_parts(geom)

    if geom is None or geom.is_empty:
        return None

    # Restore approximate original size
    geom = geom.buffer(
        OPENING_OFFSET_M,
        join_style=1
    )

    geom = keep_polygon_parts(geom)

    if geom is None or geom.is_empty:
        return None

    # Slight final inset to prevent polygons from touching again
    if FINAL_INSET_M > 0:
        geom = geom.buffer(
            -FINAL_INSET_M,
            join_style=1
        )

    geom = keep_polygon_parts(geom)

    if geom is None or geom.is_empty:
        return None

    # Optional smoothing / curving
    if SMOOTH_M > 0:
        geom = geom.buffer(
            SMOOTH_M,
            join_style=1
        ).buffer(
            -SMOOTH_M,
            join_style=1
        )

    geom = fix_geometry(geom)
    geom = keep_polygon_parts(geom)

    return geom


# =====================================================
# READ GPKG
# =====================================================

gdf = gpd.read_file(
    INPUT_GPKG,
    layer=INPUT_LAYER
)

print("Input features:", len(gdf))
print("CRS:", gdf.crs)


# =====================================================
# CLEAN POLYGONS
# =====================================================

clean_rows = []

for idx, row in tqdm(
    gdf.iterrows(),
    total=len(gdf),
    desc="Cleaning polygons"
):
    cleaned_geom = clean_one_geometry(row.geometry)

    if cleaned_geom is None or cleaned_geom.is_empty:
        continue

    new_row = row.drop(labels="geometry").to_dict()
    new_row["geometry"] = cleaned_geom

    clean_rows.append(new_row)

cleaned = gpd.GeoDataFrame(
    clean_rows,
    geometry="geometry",
    crs=gdf.crs
)

# Split MultiPolygons into separate field plots
cleaned = cleaned.explode(
    index_parts=False,
    ignore_index=True
)

# Remove tiny slivers
cleaned = cleaned[
    cleaned.geometry.notnull() &
    (~cleaned.geometry.is_empty) &
    cleaned.geom_type.isin(["Polygon", "MultiPolygon"])
].copy()

cleaned["area_m2"] = cleaned.geometry.area
cleaned = cleaned[cleaned["area_m2"] >= MIN_AREA_M2].copy()

cleaned = cleaned.reset_index(drop=True)
cleaned["plot_id"] = cleaned.index + 1


# =====================================================
# SAVE OUTPUT
# =====================================================

safe_remove(OUTPUT_GPKG)

cleaned.to_file(
    OUTPUT_GPKG,
    layer=OUTPUT_LAYER,
    driver="GPKG"
)

print()
print("Done.")
print("Original features:", len(gdf))
print("Cleaned features :", len(cleaned))
print("Output saved:")
print(OUTPUT_GPKG)