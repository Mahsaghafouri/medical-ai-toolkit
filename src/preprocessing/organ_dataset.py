from pathlib import Path
from torch.utils.data import Dataset
import SimpleITK as sitk
import torch

from ct_utils import window_ct, normalize


class OrganDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.volume_files = sorted([
            f for f in self.data_dir.glob("volume-*.nii.gz")
            if (self.data_dir / f.name.replace("volume", "labels")).exists()
        ])

    def __len__(self):
        return len(self.volume_files)

    def __getitem__(self, idx):
        volume_path = self.volume_files[idx]
        label_path = self.data_dir / volume_path.name.replace("volume", "labels")

        image = sitk.ReadImage(str(volume_path))
        image = sitk.DICOMOrient(image, "LPS")
        volume = sitk.GetArrayFromImage(image)
        volume = window_ct(volume, level=40, width=400)
        volume = normalize(volume)

        label = sitk.ReadImage(str(label_path))
        label = sitk.DICOMOrient(label, "LPS")
        label = sitk.GetArrayFromImage(label)

        volume_tensor = torch.from_numpy(volume).float().unsqueeze(0)
        label_tensor = torch.from_numpy(label).long()
        return volume_tensor, label_tensor


dataset = OrganDataset("data/sample_ct/OrganSegmentations")
print(len(dataset))

image, label = dataset[0]
print(image.shape, image.dtype)
print(label.shape, label.dtype)