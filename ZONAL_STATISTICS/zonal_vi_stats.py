# zonal_vi_stats_to_gpkg.py

import argparse
import re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterstats import zonal_stats
from tqdm import tqdm


def get_first_layer(gpkg_path):
    try:
        import fiona
        layers = fiona.listlayers(gpkg_path)
        if not layers:
            raise ValueError("No layers found in the GeoPackage.")
        return layers[0]
    except Exception as e:
        raise RuntimeError(
            "Could not determine the first GPKG layer. "
            "Please specify --layer manually."
        ) from e


def sanitize_field_name(name, max_len=45):
    """
    Makes safe GeoPackage field names.
    """
    name = re.sub(r"[^A-Za-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")

    if not name:
        name = "vi"

    if name[0].isdigit():
        name = f"vi_{name}"

    return name[:max_len]


def make_unique_column(base, existing):
    """
    Avoid duplicate attribute names.
    """
    base = sanitize_field_name(base)
    candidate = base
    counter = 1

    while candidate in existing:
        suffix = f"_{counter}"
        candidate = f"{base[:45-len(suffix)]}{suffix}"
        counter += 1

    existing.add(candidate)
    return candidate


def find_vi_rasters(vi_folder, raster_pattern):
    vi_folder = Path(vi_folder)

    rasters = sorted(vi_folder.glob(raster_pattern))

    rasters = [
        r for r in rasters
        if r.suffix.lower() in [".tif", ".tiff"]
    ]

    if not rasters:
        raise FileNotFoundError(
            f"No raster files found in {vi_folder} using pattern {raster_pattern}"
        )

    return rasters


def compute_zonal_for_one_raster(task):
    """
    Worker function. Computes zonal statistics for one VI raster.
    """

    (
        gpkg_path,
        layer,
        raster_path,
        stats_list,
        all_touched,
        nodata_override,
        col_map
    ) = task

    gpkg_path = Path(gpkg_path)
    raster_path = Path(raster_path)

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        raster_nodata = src.nodata

    nodata_value = nodata_override if nodata_override is not None else raster_nodata

    gdf = gpd.read_file(gpkg_path, layer=layer)
    n_features = len(gdf)

    results = {
        col_name: [np.nan] * n_features
        for col_name in col_map.values()
    }

    valid_geom_mask = gdf.geometry.notna() & ~gdf.geometry.is_empty

    if valid_geom_mask.sum() == 0:
        return raster_path.name, results

    gdf_valid = gdf.loc[valid_geom_mask].copy()

    if gdf_valid.crs is None:
        raise ValueError("The polygon GPKG layer has no CRS.")

    if raster_crs is None:
        raise ValueError(f"The raster has no CRS: {raster_path}")

    if gdf_valid.crs != raster_crs:
        gdf_valid = gdf_valid.to_crs(raster_crs)

    features = list(gdf_valid.iterfeatures())

    zs = zonal_stats(
        features,
        str(raster_path),
        stats=stats_list,
        nodata=nodata_value,
        all_touched=all_touched,
        raster_out=False,
        geojson_out=False
    )

    for local_i, original_index in enumerate(gdf_valid.index):
        for stat_name in stats_list:
            col_name = col_map[stat_name]
            value = zs[local_i].get(stat_name, np.nan)

            if value is None:
                value = np.nan

            results[col_name][original_index] = value

    return raster_path.name, results


def add_polygon_area_columns(gdf, reference_raster_path):
    """
    Adds polygon area in m2 and hectares using the CRS of the raster.
    """
    with rasterio.open(reference_raster_path) as src:
        raster_crs = src.crs

    if gdf.crs is None:
        raise ValueError("The polygon GPKG layer has no CRS.")

    if raster_crs is None:
        raise ValueError("The reference raster has no CRS.")

    gdf_projected = gdf.to_crs(raster_crs)

    gdf["poly_area_m2"] = gdf_projected.geometry.area
    gdf["poly_area_ha"] = gdf["poly_area_m2"] / 10000.0

    return gdf


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute zonal statistics for vegetation index rasters "
            "and add the results to a polygon GeoPackage attribute table."
        )
    )

    parser.add_argument(
        "gpkg",
        help="Input polygon GeoPackage file."
    )

    parser.add_argument(
        "vi_folder",
        help="Folder containing vegetation index GeoTIFF files such as NDVI.tif, NDRE.tif, GNDVI.tif."
    )

    parser.add_argument(
        "output_gpkg",
        help="Output GeoPackage with zonal VI statistics added."
    )

    parser.add_argument(
        "--layer",
        default=None,
        help="Name of polygon layer inside the GPKG. If not provided, the first layer is used."
    )

    parser.add_argument(
        "--output-layer",
        default=None,
        help="Output layer name. Default is input layer name plus '_zonal_vi'."
    )

    parser.add_argument(
        "--raster-pattern",
        default="*.tif",
        help="Raster filename pattern inside the VI folder. Default: *.tif"
    )

    parser.add_argument(
        "--stats",
        nargs="+",
        default=["count", "min", "mean", "median", "max", "std"],
        help="Zonal statistics to compute. Default: count min mean median max std"
    )

    parser.add_argument(
        "--nodata",
        type=float,
        default=None,
        help="Override raster NoData value. Example: --nodata -9999"
    )

    parser.add_argument(
        "--all-touched",
        action="store_true",
        help=(
            "Include all pixels touched by a polygon. "
            "Use this for very small polygons; otherwise leave off."
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers. Start with 1 or 2 for large rasters."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output GeoPackage if it already exists."
    )

    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV output of the attribute table without geometry."
    )

    args = parser.parse_args()

    gpkg_path = Path(args.gpkg)
    vi_folder = Path(args.vi_folder)
    output_gpkg = Path(args.output_gpkg)

    if not gpkg_path.exists():
        raise FileNotFoundError(f"GPKG not found: {gpkg_path}")

    if not vi_folder.exists():
        raise FileNotFoundError(f"VI folder not found: {vi_folder}")

    layer = args.layer or get_first_layer(gpkg_path)
    output_layer = args.output_layer or f"{layer}_zonal_vi"

    if output_gpkg.exists() and args.overwrite:
        output_gpkg.unlink()

    if output_gpkg.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_gpkg}. "
            "Use --overwrite to replace it."
        )

    vi_rasters = find_vi_rasters(vi_folder, args.raster_pattern)

    print("\nInput GPKG:", gpkg_path)
    print("Input layer:", layer)
    print("VI folder:", vi_folder)
    print("Number of VI rasters:", len(vi_rasters))
    print("Statistics:", args.stats)
    print("All touched:", args.all_touched)
    print("Workers:", args.workers)
    print()

    gdf_out = gpd.read_file(gpkg_path, layer=layer)

    if gdf_out.empty:
        raise ValueError("The input polygon layer is empty.")

    if gdf_out.crs is None:
        raise ValueError("The polygon GPKG layer has no CRS.")

    gdf_out = add_polygon_area_columns(gdf_out, vi_rasters[0])

    existing_cols = set(gdf_out.columns)

    tasks = []

    for raster_path in vi_rasters:
        vi_name = sanitize_field_name(raster_path.stem)

        col_map = {}

        for stat_name in args.stats:
            base_col = f"{vi_name}_{stat_name}"
            col_map[stat_name] = make_unique_column(base_col, existing_cols)

        task = (
            str(gpkg_path),
            layer,
            str(raster_path),
            args.stats,
            args.all_touched,
            args.nodata,
            col_map
        )

        tasks.append(task)

    if args.workers <= 1:
        for task in tqdm(tasks, desc="Processing VI rasters"):
            raster_name, result_cols = compute_zonal_for_one_raster(task)

            for col_name, values in result_cols.items():
                gdf_out[col_name] = values

            print(f"Finished: {raster_name}")

    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(compute_zonal_for_one_raster, task)
                for task in tasks
            ]

            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing VI rasters"):
                raster_name, result_cols = future.result()

                for col_name, values in result_cols.items():
                    gdf_out[col_name] = values

                print(f"Finished: {raster_name}")

    output_gpkg.parent.mkdir(parents=True, exist_ok=True)

    gdf_out.to_file(
        output_gpkg,
        layer=output_layer,
        driver="GPKG"
    )

    print("\nFinished.")
    print("Output GPKG:", output_gpkg)
    print("Output layer:", output_layer)

    if args.csv:
        csv_path = Path(args.csv)
        attribute_table = pd.DataFrame(gdf_out.drop(columns="geometry"))
        attribute_table.to_csv(csv_path, index=False)
        print("CSV table:", csv_path)


if __name__ == "__main__":
    main()