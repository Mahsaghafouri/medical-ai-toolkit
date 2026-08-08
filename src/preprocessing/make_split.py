import random
import json
from organ_dataset import OrganDataset

random.seed(42)

dataset = OrganDataset("data/sample_ct/OrganSegmentations")
all_files = [f.name for f in dataset.volume_files]
random.shuffle(all_files)

split_idx = int(0.8 * len(all_files))
split = {
    "train": all_files[:split_idx],
    "val": all_files[split_idx:],
}

with open("data/split.json", "w") as f:
    json.dump(split, f, indent=2)

print(f"Train: {len(split['train'])}, Val: {len(split['val'])}")
