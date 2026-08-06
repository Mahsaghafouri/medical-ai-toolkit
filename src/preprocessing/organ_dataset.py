from pathlib import Path
from torch.utils.data import Dataset       # base class that gives us the __len__/__getitem__ contract
import SimpleITK as sitk                   # reads NIfTI files, handles orientation/spacing
import torch
import matplotlib.pyplot as plt

from ct_utils import window_ct, normalize  # our own preprocessing functions from Lesson 4


class OrganDataset(Dataset):
    def __init__(self, data_dir):
        # __init__ runs ONCE, when the dataset object is first created.
        # Its job: find and remember every valid CT + label pair, nothing more.

        self.data_dir = Path(data_dir)  # store the folder path on THIS object (self),
                                         # so __len__ and __getitem__ can use it later

        # Find every volume file, but only keep it if a matching label file
        # actually exists too — this protects us from the broken 0 KB files
        # left over from the interrupted Aspera download.
        self.volume_files = sorted([
            f for f in self.data_dir.glob("volume-*.nii.gz")
            if (self.data_dir / f.name.replace("volume", "labels")).exists()
        ])

    def __len__(self):
        # Answers: "how many examples do you have in total?"
        # Lets Python's built-in len(dataset) work on our custom object.
        return len(self.volume_files)

    def __getitem__(self, idx):
        # Answers: "give me example number idx, fully loaded and ready."
        # PyTorch calls this automatically, once per index, during training.

        # --- Step 1: figure out which two files belong to this idx ---
        volume_path = self.volume_files[idx]
        label_path = self.data_dir / volume_path.name.replace("volume", "labels")

        # --- Step 2: load + preprocess the CT scan ---
        image = sitk.ReadImage(str(volume_path))
        image = sitk.DICOMOrient(image, "LPS")     # fix orientation (NIfTI=RAS, DICOM/clinical=LPS)
        volume = sitk.GetArrayFromImage(image)     # convert to NumPy array, shape (z, y, x)
        volume = window_ct(volume, level=40, width=400)  # clip to soft-tissue HU range
        volume = normalize(volume)                 # scale to [0, 1] for the neural network
        # NOTE: window BEFORE normalize — otherwise extreme HU outliers would
        # stretch the [0,1] range and wash out the contrast that matters.

        # --- Step 3: load the label mask (NO windowing/normalizing!) ---
        label = sitk.ReadImage(str(label_path))
        label = sitk.DICOMOrient(label, "LPS")     # must match the image's orientation exactly
        label = sitk.GetArrayFromImage(label)
        # Labels are organ CLASS NUMBERS (0=background, 1=liver, etc.),
        # not tissue intensities — so we never window or normalize them.

        # --- Step 4: convert both to PyTorch tensors ---
        volume_tensor = torch.from_numpy(volume).float().unsqueeze(0)
        # .float()     -> intensities are decimal values
        # .unsqueeze(0) -> adds the "channel" dimension PyTorch expects (CT has 1 channel)
        # final shape: (1, depth, height, width)

        label_tensor = torch.from_numpy(label).long()
        # .long() -> labels are whole-number classes, not decimals
        # no channel dimension needed for the label
        # final shape: (depth, height, width)

        return volume_tensor, label_tensor


# ---------------- Using the Dataset ----------------

# Create the dataset object -> this runs __init__ once
dataset = OrganDataset("data/sample_ct/OrganSegmentations")

# len(dataset) -> triggers __len__ -> how many valid pairs we found
print(len(dataset))

# dataset[0] -> triggers __getitem__(idx=0) -> loads + returns one real example
image, label = dataset[0]
print(image.shape, image.dtype)   # (1, D, H, W) float32
print(label.shape, label.dtype)   # (D, H, W)    int64

# Just double-checking which real files this index actually pointed to
volume_path = dataset.volume_files[0]
label_path = dataset.data_dir / volume_path.name.replace("volume", "labels")
print(volume_path)
print(label_path)

# ---------------- Visual sanity check ----------------
# Show the middle slice of the CT next to the matching label mask,
# so we can SEE that the organs and their labels actually line up.

slice_idx = image.shape[1] // 2  # image shape is (1, D, H, W) -> index 1 is depth

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image[0, slice_idx], cmap='gray')   # [0, slice_idx] drops the channel dim
plt.title('CT')

plt.subplot(1, 2, 2)
plt.imshow(label[slice_idx], cmap='tab10')     # tab10 = distinct colors per class number
plt.title('Label Mask')

plt.show()