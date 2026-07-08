# Convert the Tiff to GPKG

import os
# import torch
from samgeo import SamGeo
from samgeo.common import tms_to_geotiff



# # device = 'cuda' if torch.cuda.is_available() else 'cpu'
sam = SamGeo(
    checkpoint="sam_vit_h_4b8939.pth",
    model_type='vit_h',
    sam_kwargs=None,
)

mask = r"C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\Output\merged_orthomosaic.tif"
# sam.generate(image, mask, batch=True, foreground=True, erosion_kernel=(3, 3), mask_multiplier=255)

vector = r'C:\Users\User\Desktop\CropBioWorkflow\DEEP_LEARNING\Output\merged_orthomosaic.gpkg'
sam.tiff_to_gpkg(mask, vector, simplify_tolerance=None)