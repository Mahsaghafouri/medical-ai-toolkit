import random
import json
from organ_dataset import OrganDataset

random.seed(42)

data_dir = "data/sample_ct/OrganSegmentations"
dataset = OrganDataset(data_dir)


def get_case_number(filename):
    # "volume-127.nii.gz" -> 127
    return int(filename.split("-")[1].split(".")[0])


# Official rule from the CT-ORG README: case numbers 0-20 = official TEST split
test_files = []
trainval_files = []

for f in dataset.volume_files:
    case_num = get_case_number(f.name)
    if case_num <= 20:
        test_files.append(f.name)
    else:
        trainval_files.append(f.name)

random.shuffle(trainval_files)
split_idx = int(0.85 * len(trainval_files))  # 85/15 within the remaining training pool
train_files = trainval_files[:split_idx]
val_files = trainval_files[split_idx:]

split = {
    "test": sorted(test_files, key=get_case_number),
    "train": train_files,
    "val": val_files,
}

with open("data/split.json", "w") as f:
    json.dump(split, f, indent=2)

print(f"Test: {len(split['test'])}, Train: {len(split['train'])}, Val: {len(split['val'])}")