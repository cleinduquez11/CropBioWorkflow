from osgeo import gdal

tif_path = r"C:\Users\alexg\Desktop\DroneData\202603_MSI_reflectance_utm51.tif"

ds = gdal.Open(tif_path)

print("File:", tif_path)
print("Raster size:", ds.RasterXSize, ds.RasterYSize)
print("Number of bands:", ds.RasterCount)
print("Projection:")
print(ds.GetProjection())

print("\nDataset metadata domains:")
domains = ds.GetMetadataDomainList()
print(domains)

for domain in domains:
    print(f"\n--- Dataset metadata domain: {domain} ---")
    metadata = ds.GetMetadata(domain)
    for key, value in metadata.items():
        print(f"{key}: {value}")

for i in range(1, ds.RasterCount + 1):
    band = ds.GetRasterBand(i)

    print(f"\n================ Band {i} ================")
    print("Description:", band.GetDescription())
    print("Color interpretation:", gdal.GetColorInterpretationName(band.GetColorInterpretation()))
    print("NoData:", band.GetNoDataValue())
    print("Scale:", band.GetScale())
    print("Offset:", band.GetOffset())

    band_domains = band.GetMetadataDomainList()
    print("Band metadata domains:", band_domains)

    for domain in band_domains:
        print(f"\n--- Band {i} metadata domain: {domain} ---")
        metadata = band.GetMetadata(domain)
        for key, value in metadata.items():
            print(f"{key}: {value}")