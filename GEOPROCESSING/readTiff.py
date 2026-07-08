import rasterio
from pathlib import Path

tif_path = r"C:\Users\alexg\Desktop\DroneData\202603_MSI_reflectance_utm51.tif"

with rasterio.open(tif_path) as src:
    print("File:", Path(tif_path).name)
    print("Number of bands:", src.count)
    print("CRS:", src.crs)
    print("Pixel size:", src.res)
    print("Data types:", src.dtypes)
    print("\nDataset-level tags:")
    print(src.tags())

    print("\nBand information:")
    for i in range(1, src.count + 1):
        print(f"\nBand {i}")
        print("Description:", src.descriptions[i - 1])
        print("Color interpretation:", src.colorinterp[i - 1])
        print("Band tags:", src.tags(i))
        print("Scale:", src.scales[i - 1])
        print("Offset:", src.offsets[i - 1])