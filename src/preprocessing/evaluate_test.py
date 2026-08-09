import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from model import SimpleUNet
from organ_dataset import OrganDataset
from class_map import NUM_CLASSES, CLASS_MAP
from train_loop import evaluate_dice  # reuse the exact same evaluation function

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data_dir = "data/sample_ct/OrganSegmentations"

    with open("data/split.json") as f:
        split = json.load(f)

    # the official, held-out test set -- reserved since Lesson 20, never trained
    # on, never used to tune anything -- this is the ONE true final evaluation
    test_files = [Path(data_dir) / name for name in split["test"]]
    test_dataset = OrganDataset(data_dir, file_list=test_files)
    print(f"Test set: {len(test_dataset)} files")

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    model = SimpleUNet().to(device)
    model.load_state_dict(torch.load("models/best_model.pth"))
    print("Loaded best_model.pth\n")

    class_names = [CLASS_MAP[i] for i in range(NUM_CLASSES)]
    evaluate_dice(model, test_loader, device, NUM_CLASSES, class_names)