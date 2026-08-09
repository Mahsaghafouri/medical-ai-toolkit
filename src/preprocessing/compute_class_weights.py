from collections import Counter
import torch
from organ_dataset import OrganDataset

dataset = OrganDataset("data/sample_ct/OrganSegmentations")

counts = Counter()
for i in range(len(dataset)):
    _, label = dataset[i]
    vals, nums = torch.unique(label, return_counts=True)
    for v, n in zip(vals.tolist(), nums.tolist()):
        counts[v] += n
    print(f"{i+1}/{len(dataset)} done")

print("\nRaw voxel counts per class:")
for class_id in sorted(counts):
    print(f"  Class {class_id}: {counts[class_id]:,} voxels")

# --- NEW: calculate and cap the weights ---
total_voxels = sum(counts.values())
num_classes = len(counts)
MAX_WEIGHT = 20.0

weights = {}
for class_id in sorted(counts):
    raw_weight = total_voxels / (num_classes * counts[class_id])
    weights[class_id] = min(raw_weight, MAX_WEIGHT)

print("\nFinal class weights (capped at", MAX_WEIGHT, "):")
for class_id in sorted(weights):
    print(f"  Class {class_id}: {weights[class_id]:.3f}")