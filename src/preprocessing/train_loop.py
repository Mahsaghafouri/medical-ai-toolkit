import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from model import SimpleUNet
from organ_dataset import OrganDataset


def crop_patch(volume, label, size=(32, 128, 128)):
    d, h, w = volume.shape[-3:]
    pd, ph, pw = size
    d0 = torch.randint(0, d - pd + 1, (1,)).item()
    h0 = torch.randint(0, h - ph + 1, (1,)).item()
    w0 = torch.randint(0, w - pw + 1, (1,)).item()
    volume_patch = volume[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    label_patch = label[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    return volume_patch, label_patch


if __name__ == "__main__":
    data_dir = "data/sample_ct/OrganSegmentations"

    with open("data/split.json") as f:
        split = json.load(f)

    train_files = [Path(data_dir) / name for name in split["train"]]
    val_files = [Path(data_dir) / name for name in split["val"]]

    train_dataset = OrganDataset(data_dir, file_list=train_files)
    val_dataset = OrganDataset(data_dir, file_list=val_files)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    loader = DataLoader(train_dataset, batch_size=1, shuffle=True)

    model = SimpleUNet()
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 5

    for epoch in range(epochs):
        epoch_losses = []   # NEW: collect every step's loss this epoch

        for images, labels in loader:
            images, labels = crop_patch(images, labels, size=(32, 128, 128))

            optimizer.zero_grad()
            output = model(images)
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())   # NEW: save this step's number
            print(f"  step loss: {loss.item():.4f}")

        avg_loss = sum(epoch_losses) / len(epoch_losses)   # NEW: average across the whole epoch
        print(f"Epoch {epoch+1}/{epochs} — average loss: {avg_loss:.4f}")