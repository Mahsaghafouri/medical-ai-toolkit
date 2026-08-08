from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import SimpleITK as sitk
import torch
import matplotlib.pyplot as plt
from ct_utils import window_ct, normalize


MIN_SIZE_BYTES = 100_000  # real files are MBs; broken downloads are 0 KB


def is_valid_pair(volume_path, label_path):
    # checks label exists AND both files are actually real, not empty
    return (
        label_path.exists()
        and volume_path.stat().st_size > MIN_SIZE_BYTES
        and label_path.stat().st_size > MIN_SIZE_BYTES
    )


class OrganDataset(Dataset):
    def __init__(self, data_dir, file_list=None):
        # runs once — finds all valid volume/label pairs
        self.data_dir = Path(data_dir)

        if file_list is not None:
            self.volume_files = file_list  # use a pre-made list (for train/val split)
        else:
            self.volume_files = sorted([
                f for f in self.data_dir.glob("volume-*.nii.gz")
                if is_valid_pair(f, self.data_dir / f.name.replace("volume", "labels"))
            ])

    def __len__(self):
        # how many valid pairs total
        return len(self.volume_files)

    def __getitem__(self, idx):
        # loads + returns one CT + label pair, fully processed

        volume_path = self.volume_files[idx]
        label_path = self.data_dir / volume_path.name.replace("volume", "labels")

        # --- load + preprocess CT ---
        image = sitk.ReadImage(str(volume_path))
        image = sitk.DICOMOrient(image, "LPS")     # fix orientation
        volume = sitk.GetArrayFromImage(image)     # -> NumPy, shape (z, y, x)
        volume = window_ct(volume, level=40, width=400)  # soft tissue window
        volume = normalize(volume)                 # scale to [0, 1]
        # window BEFORE normalize, always

        # --- load label (no windowing/normalizing!) ---
        label = sitk.ReadImage(str(label_path))
        label = sitk.DICOMOrient(label, "LPS")     # must match image orientation
        label = sitk.GetArrayFromImage(label)
        # labels are class numbers, not intensities

        # --- convert to tensors ---
        volume_tensor = torch.from_numpy(volume).float().unsqueeze(0)
        # float = decimal intensities, unsqueeze(0) = add channel dim

        label_tensor = torch.from_numpy(label).long()
        # long = integer class labels, no channel dim needed

        return volume_tensor, label_tensor


# ---------------- Using the Dataset ----------------

if __name__ == "__main__":

    dataset = OrganDataset("data/sample_ct/OrganSegmentations")
    print(len(dataset))

    image, label = dataset[0]
    print(image.shape, image.dtype)
    print(label.shape, label.dtype)

    volume_path = dataset.volume_files[0]
    label_path = dataset.data_dir / volume_path.name.replace("volume", "labels")
    print(volume_path)
    print(label_path)

    slice_idx = image.shape[1] // 2
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(image[0, slice_idx], cmap='gray')
    plt.title('CT')
    plt.subplot(1, 2, 2)
    plt.imshow(label[slice_idx], cmap='tab10')
    plt.title('Label Mask')
    plt.show()

    # num_workers=2 loads data in parallel using 2 worker processes
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2)
    for images, labels in loader:
        print(images.shape, labels.shape)
        break