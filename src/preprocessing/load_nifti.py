import SimpleITK as sitk 
import numpy as np 
import matplotlib.pyplot as plt
from pathlib import Path

from ct_utils import normalize

# Path to NIfTI file
nifti_path = 'data/sample_ct/OrganSegmentations/volume-0.nii.gz'
if not Path(nifti_path).exists():
    print(f'File not found: {nifti_path}')
    print('Put a .nii or .nii.gz file in data/sample_ct/')
    exit()


# Load image
image = sitk.ReadImage(nifti_path)

# Convert to NumPy (z, y, x)
volume = sitk.GetArrayFromImage(image)

print('Shape:', volume.shape)
print('Spacing:', image.GetSpacing())
print('Intensity range:', volume.min(), volume.max())

# Normalize
volume = normalize(volume)

# Show middle slice
middle = volume[volume.shape[0] // 2]

plt.imshow(middle, cmap='gray')
plt.title('Middle NIfTI Slice')
plt.axis('off')
plt.show()


