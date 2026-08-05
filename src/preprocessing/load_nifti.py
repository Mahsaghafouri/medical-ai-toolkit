import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from ct_utils import window_ct, normalize

nifti_path = 'data/sample_ct/OrganSegmentations/volume-1.nii.gz'
if not Path(nifti_path).exists():
    print(f'File not found: {nifti_path}')
    exit()

image = sitk.ReadImage(nifti_path)
image = sitk.DICOMOrient(image, 'LPS')   # fix orientation first
volume = sitk.GetArrayFromImage(image)

print('Shape:', volume.shape)
print('Spacing:', image.GetSpacing())
print('Intensity range:', volume.min(), volume.max())

# Window, THEN normalize
volume = window_ct(volume, level=40, width=400)   # soft tissue window
volume = normalize(volume)

middle = volume[volume.shape[0] // 3]

plt.imshow(middle, cmap='gray')
plt.title('Middle NIfTI Slice — Soft Tissue Window')
plt.axis('off')
plt.show()