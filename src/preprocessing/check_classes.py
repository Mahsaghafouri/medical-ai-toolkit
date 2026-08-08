"""
Scan every real label file and find every distinct class value that
actually appears in the dataset -- the true, empirical answer, instead
of trusting an assumed class count.
"""
import torch
from organ_dataset import OrganDataset

dataset = OrganDataset("data/sample_ct/OrganSegmentations")

all_values = set()
for i in range(len(dataset)):
    _, label = dataset[i]
    values = torch.unique(label).tolist()
    all_values.update(values)
    print(f"{dataset.volume_files[i].name}: classes present = {sorted(values)}")

print("\nALL distinct classes found across the whole dataset:", sorted(all_values))
print("Total distinct classes:", len(all_values))