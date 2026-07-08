# batch_vegetation_indices.py

import argparse
import math
from pathlib import Path
from contextlib import ExitStack
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import rasterio
from rasterio.windows import Window

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


# ---------------------------------------------------------
# Vegetation indices available for Green, Red, Red Edge, NIR
# ---------------------------------------------------------
INDEX_FORMULAS = {
    "NDVI": "(NIR - Red) / (NIR + Red)",
    "GNDVI": "(NIR - Green) / (NIR + Green)",
    "NDRE": "(NIR - RedEdge) / (NIR + RedEdge)",
    "SAVI": "1.5 * (NIR - Red) / (NIR + Red + 0.5)",
    "OSAVI": "1.16 * (NIR - Red) / (NIR + Red + 0.16)",
    "MSAVI2": "(2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2",
    "EVI2": "2.5 * (NIR - Red) / (NIR + 2.4*Red + 1)",
    "DVI": "NIR - Red",
    "RDVI": "(NIR - Red) / sqrt(NIR + Red)",
    "RVI": "NIR / Red",
    "NGRDI": "(Green - Red) / (Green + Red)",
    "CI_GREEN": "(NIR / Green) - 1",
    "CI_RE": "(NIR / RedEdge) - 1",
    "CCCI": "NDRE / NDVI",
    "MTCI": "(NIR - RedEdge) / (RedEdge - Red)",
    "MCARI": "((RedEdge - Red) - 0.2*(RedEdge - Green)) * (RedEdge / Red)",
    "TCARI": "3 * ((RedEdge - Red) - 0.2*(RedEdge - Green)*(RedEdge / Red))",
    "MCARI_OSAVI": "MCARI / OSAVI",
    "MTVI2": "1.5*(1.2*(NIR-Green)-2.5*(Red-Green)) / sqrt((2*NIR+1)^2 - (6*NIR - 5*sqrt(Red)) - 0.5)",
    "NDWI_GREEN_NIR": "(Green - NIR) / (Green + NIR)"
}

CORE_INDICES = [
    "NDVI",
    "NDRE",
    "GNDVI",
    "SAVI",
    "OSAVI",
    "MSAVI2",
    "EVI2",
    "CI_GREEN",
    "CI_RE"
]

ALL_INDICES = list(INDEX_FORMULAS.keys())


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------
def iter_windows(width, height, tile_size):
    """
    Generate fixed-size processing windows.
    This avoids loading the full orthomosaic into RAM.
    """
    for row_off in range(0, height, tile_size):
        win_height = min(tile_size, height - row_off)

        for col_off in range(0, width, tile_size):
            win_width = min(tile_size, width - col_off)

            yield Window(
                col_off=col_off,
                row_off=row_off,
                width=win_width,
                height=win_height
            )


def read_multispectral_tile(src, window, zero_is_nodata=True):
    """
    Reads bands using the assumed DJI multispectral order:
    Band 1 = Green
    Band 2 = Red
    Band 3 = Red Edge
    Band 4 = NIR
    """
    arr = src.read(
        [1, 2, 3, 4],
        window=window,
        out_dtype="float32",
        masked=False
    )

    green = arr[0]
    red = arr[1]
    red_edge = arr[2]
    nir = arr[3]

    valid = np.isfinite(arr).all(axis=0)

    if src.nodata is not None:
        valid &= ~np.any(arr == src.nodata, axis=0)

    # For reflectance orthomosaics, zero is often background / outside mosaic.
    if zero_is_nodata:
        valid &= np.any(arr > 0, axis=0)

    return green, red, red_edge, nir, valid


def safe_divide(numerator, denominator, valid, nodata, eps):
    """
    Safe division that avoids divide-by-zero and writes NoData where invalid.
    """
    out = np.full(numerator.shape, nodata, dtype=np.float32)

    mask = (
        valid
        & np.isfinite(numerator)
        & np.isfinite(denominator)
        & (np.abs(denominator) > eps)
    )

    out[mask] = (numerator[mask] / denominator[mask]).astype(np.float32)

    return out


def finalize(values, valid, nodata):
    """
    Converts computed values to float32 and applies NoData mask.
    """
    out = np.full(values.shape, nodata, dtype=np.float32)

    mask = valid & np.isfinite(values)

    out[mask] = values[mask].astype(np.float32)

    return out


# ---------------------------------------------------------
# Vegetation index calculation
# ---------------------------------------------------------
def compute_index(index_name, green, red, red_edge, nir, valid, nodata=-9999.0, eps=1e-6):
    """
    Compute one vegetation index for one tile.
    """

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):

        if index_name == "NDVI":
            return safe_divide(nir - red, nir + red, valid, nodata, eps)

        elif index_name == "GNDVI":
            return safe_divide(nir - green, nir + green, valid, nodata, eps)

        elif index_name == "NDRE":
            return safe_divide(nir - red_edge, nir + red_edge, valid, nodata, eps)

        elif index_name == "SAVI":
            return safe_divide(
                1.5 * (nir - red),
                nir + red + 0.5,
                valid,
                nodata,
                eps
            )

        elif index_name == "OSAVI":
            return safe_divide(
                1.16 * (nir - red),
                nir + red + 0.16,
                valid,
                nodata,
                eps
            )

        elif index_name == "MSAVI2":
            inside = (2 * nir + 1) ** 2 - 8 * (nir - red)
            values = (2 * nir + 1 - np.sqrt(np.maximum(inside, 0))) / 2
            return finalize(values, valid & (inside >= 0), nodata)

        elif index_name == "EVI2":
            return safe_divide(
                2.5 * (nir - red),
                nir + 2.4 * red + 1,
                valid,
                nodata,
                eps
            )

        elif index_name == "DVI":
            return finalize(nir - red, valid, nodata)

        elif index_name == "RDVI":
            denominator = np.sqrt(np.maximum(nir + red, 0))
            return safe_divide(nir - red, denominator, valid, nodata, eps)

        elif index_name == "RVI":
            return safe_divide(nir, red, valid, nodata, eps)

        elif index_name == "NGRDI":
            return safe_divide(green - red, green + red, valid, nodata, eps)

        elif index_name == "CI_GREEN":
            return safe_divide(nir - green, green, valid, nodata, eps)

        elif index_name == "CI_RE":
            return safe_divide(nir - red_edge, red_edge, valid, nodata, eps)

        elif index_name == "CCCI":
            ndvi = safe_divide(nir - red, nir + red, valid, nodata, eps)
            ndre = safe_divide(nir - red_edge, nir + red_edge, valid, nodata, eps)

            valid_ccci = (
                valid
                & (ndvi != nodata)
                & (ndre != nodata)
            )

            return safe_divide(ndre, ndvi, valid_ccci, nodata, eps)

        elif index_name == "MTCI":
            return safe_divide(
                nir - red_edge,
                red_edge - red,
                valid,
                nodata,
                eps
            )

        elif index_name == "MCARI":
            ratio = safe_divide(red_edge, red, valid, nodata, eps)

            valid_mcari = valid & (ratio != nodata)

            values = ((red_edge - red) - 0.2 * (red_edge - green)) * ratio

            return finalize(values, valid_mcari, nodata)

        elif index_name == "TCARI":
            ratio = safe_divide(red_edge, red, valid, nodata, eps)

            valid_tcari = valid & (ratio != nodata)

            values = 3 * (
                (red_edge - red)
                - 0.2 * (red_edge - green) * ratio
            )

            return finalize(values, valid_tcari, nodata)

        elif index_name == "MCARI_OSAVI":
            ratio = safe_divide(red_edge, red, valid, nodata, eps)

            mcari = ((red_edge - red) - 0.2 * (red_edge - green)) * ratio

            osavi = safe_divide(
                1.16 * (nir - red),
                nir + red + 0.16,
                valid,
                nodata,
                eps
            )

            valid_mo = (
                valid
                & (ratio != nodata)
                & (osavi != nodata)
            )

            return safe_divide(mcari, osavi, valid_mo, nodata, eps)

        elif index_name == "MTVI2":
            numerator = 1.5 * (
                1.2 * (nir - green)
                - 2.5 * (red - green)
            )

            inside = (
                (2 * nir + 1) ** 2
                - (6 * nir - 5 * np.sqrt(np.maximum(red, 0)))
                - 0.5
            )

            denominator = np.sqrt(np.maximum(inside, 0))

            return safe_divide(
                numerator,
                denominator,
                valid & (inside > 0),
                nodata,
                eps
            )

        elif index_name == "NDWI_GREEN_NIR":
            return safe_divide(green - nir, green + nir, valid, nodata, eps)

        else:
            raise ValueError(f"Unsupported index: {index_name}")


# ---------------------------------------------------------
# Output profile
# ---------------------------------------------------------
def make_output_profile(src, nodata, compress, block_size):
    profile = src.profile.copy()

    # Remove settings that may not be appropriate for single-band float output.
    profile.pop("photometric", None)
    profile.pop("interleave", None)

    profile.update(
        driver="GTiff",
        count=1,
        dtype="float32",
        nodata=nodata,
        tiled=True,
        blockxsize=block_size,
        blockysize=block_size,
        compress=compress,
        predictor=3,
        BIGTIFF="YES",
        NUM_THREADS="ALL_CPUS"
    )

    return profile


def write_output_tags(dst, index_name, zero_is_nodata):
    dst.set_band_description(1, index_name)

    dst.update_tags(
        index=index_name,
        formula=INDEX_FORMULAS[index_name],
        source_band_order="Band 1=Green; Band 2=Red; Band 3=Red Edge; Band 4=NIR",
        zero_is_nodata=str(zero_is_nodata)
    )

    dst.update_tags(
        1,
        index=index_name,
        formula=INDEX_FORMULAS[index_name]
    )


# ---------------------------------------------------------
# Sequential mode: most disk-efficient
# ---------------------------------------------------------
def run_sequential(
    input_tif,
    output_dir,
    indices,
    tile_size,
    block_size,
    nodata,
    eps,
    compress,
    zero_is_nodata,
    overwrite
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(input_tif) as src:

            if src.count < 4:
                raise ValueError("Input raster must have at least 4 bands.")

            profile = make_output_profile(src, nodata, compress, block_size)

            output_paths = {
                index_name: output_dir / f"{index_name}.tif"
                for index_name in indices
            }

            for index_name, path in output_paths.items():
                if path.exists() and not overwrite:
                    raise FileExistsError(
                        f"Output already exists: {path}. Use --overwrite to replace it."
                    )

            total_tiles = (
                math.ceil(src.width / tile_size)
                * math.ceil(src.height / tile_size)
            )

            with ExitStack() as stack:
                dst_files = {}

                for index_name, path in output_paths.items():
                    dst = stack.enter_context(
                        rasterio.open(path, "w", **profile)
                    )
                    write_output_tags(dst, index_name, zero_is_nodata)
                    dst_files[index_name] = dst

                windows = iter_windows(src.width, src.height, tile_size)

                for window in tqdm(windows, total=total_tiles, desc="Processing tiles"):
                    green, red, red_edge, nir, valid = read_multispectral_tile(
                        src,
                        window,
                        zero_is_nodata=zero_is_nodata
                    )

                    for index_name in indices:
                        out = compute_index(
                            index_name,
                            green,
                            red,
                            red_edge,
                            nir,
                            valid,
                            nodata=nodata,
                            eps=eps
                        )

                        dst_files[index_name].write(out, 1, window=window)

    print("\nFinished.")
    print(f"Outputs saved in: {output_dir}")


# ---------------------------------------------------------
# Parallel mode: one output index per worker
# ---------------------------------------------------------
def process_one_index_worker(args):
    (
        input_tif,
        output_dir,
        index_name,
        tile_size,
        block_size,
        nodata,
        eps,
        compress,
        zero_is_nodata,
        overwrite
    ) = args

    input_tif = str(input_tif)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_path = output_dir / f"{index_name}.tif"

    if out_path.exists() and not overwrite:
        return f"Skipped existing file: {out_path}"

    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(input_tif) as src:

            if src.count < 4:
                raise ValueError("Input raster must have at least 4 bands.")

            profile = make_output_profile(src, nodata, compress, block_size)

            total_tiles = (
                math.ceil(src.width / tile_size)
                * math.ceil(src.height / tile_size)
            )

            with rasterio.open(out_path, "w", **profile) as dst:
                write_output_tags(dst, index_name, zero_is_nodata)

                windows = iter_windows(src.width, src.height, tile_size)

                for window in tqdm(
                    windows,
                    total=total_tiles,
                    desc=f"{index_name}",
                    leave=False
                ):
                    green, red, red_edge, nir, valid = read_multispectral_tile(
                        src,
                        window,
                        zero_is_nodata=zero_is_nodata
                    )

                    out = compute_index(
                        index_name,
                        green,
                        red,
                        red_edge,
                        nir,
                        valid,
                        nodata=nodata,
                        eps=eps
                    )

                    dst.write(out, 1, window=window)

    return f"Finished: {out_path}"


def run_parallel(
    input_tif,
    output_dir,
    indices,
    tile_size,
    block_size,
    nodata,
    eps,
    compress,
    zero_is_nodata,
    overwrite,
    workers
):
    tasks = [
        (
            input_tif,
            output_dir,
            index_name,
            tile_size,
            block_size,
            nodata,
            eps,
            compress,
            zero_is_nodata,
            overwrite
        )
        for index_name in indices
    ]

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(process_one_index_worker, task) for task in tasks]

        for future in as_completed(futures):
            print(future.result())

    print("\nFinished.")
    print(f"Outputs saved in: {output_dir}")


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------
def resolve_indices(requested):
    requested_upper = [item.upper() for item in requested]

    if "ALL" in requested_upper:
        return ALL_INDICES

    if "CORE" in requested_upper:
        return CORE_INDICES

    valid_names = set(ALL_INDICES)

    invalid = [name for name in requested_upper if name not in valid_names]

    if invalid:
        raise ValueError(
            f"Invalid index name(s): {invalid}\n"
            f"Available indices: {ALL_INDICES}"
        )

    return requested_upper


def main():
    parser = argparse.ArgumentParser(
        description="Compute vegetation indices from a 4-band DJI multispectral reflectance GeoTIFF."
    )

    parser.add_argument(
        "input_tif",
        help="Input 4-band multispectral reflectance GeoTIFF"
    )

    parser.add_argument(
        "output_dir",
        help="Folder where output vegetation index GeoTIFFs will be saved"
    )

    parser.add_argument(
        "--indices",
        nargs="+",
        default=["core"],
        help=(
            "Indices to compute. Use 'core', 'all', or specific names. "
            f"Available: {ALL_INDICES}"
        )
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel workers. Use 1 for most disk-efficient processing."
    )

    parser.add_argument(
        "--tile-size",
        type=int,
        default=1024,
        help="Processing tile size in pixels. Larger values may be faster but use more RAM."
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=512,
        help="Output GeoTIFF internal block size."
    )

    parser.add_argument(
        "--nodata",
        type=float,
        default=-9999.0,
        help="NoData value for output rasters."
    )

    parser.add_argument(
        "--eps",
        type=float,
        default=1e-6,
        help="Small denominator threshold to avoid divide-by-zero."
    )

    parser.add_argument(
        "--compress",
        default="DEFLATE",
        choices=["DEFLATE", "LZW", "ZSTD", "NONE"],
        help="GeoTIFF compression method."
    )

    parser.add_argument(
        "--keep-zero",
        action="store_true",
        help="Do not treat zero reflectance pixels as NoData."
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files."
    )

    parser.add_argument(
        "--list-indices",
        action="store_true",
        help="List available indices and exit."
    )

    args = parser.parse_args()

    if args.list_indices:
        print("\nAvailable indices:\n")
        for name, formula in INDEX_FORMULAS.items():
            print(f"{name}: {formula}")
        return

    selected_indices = resolve_indices(args.indices)

    zero_is_nodata = not args.keep_zero

    print("\nInput:", args.input_tif)
    print("Output folder:", args.output_dir)
    print("Selected indices:", selected_indices)
    print("Band order: Band 1=Green, Band 2=Red, Band 3=Red Edge, Band 4=NIR")
    print("Zero treated as NoData:", zero_is_nodata)
    print("Workers:", args.workers)
    print()

    if args.workers <= 1:
        run_sequential(
            input_tif=args.input_tif,
            output_dir=args.output_dir,
            indices=selected_indices,
            tile_size=args.tile_size,
            block_size=args.block_size,
            nodata=args.nodata,
            eps=args.eps,
            compress=args.compress,
            zero_is_nodata=zero_is_nodata,
            overwrite=args.overwrite
        )
    else:
        run_parallel(
            input_tif=args.input_tif,
            output_dir=args.output_dir,
            indices=selected_indices,
            tile_size=args.tile_size,
            block_size=args.block_size,
            nodata=args.nodata,
            eps=args.eps,
            compress=args.compress,
            zero_is_nodata=zero_is_nodata,
            overwrite=args.overwrite,
            workers=args.workers
        )


if __name__ == "__main__":
    main()