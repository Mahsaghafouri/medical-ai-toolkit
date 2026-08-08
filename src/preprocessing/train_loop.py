import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from model import SimpleUNet
from organ_dataset import OrganDataset
from class_map import NUM_CLASSES


def crop_patch(volume, label, size=(32, 128, 128)):
    d, h, w = volume.shape[-3:]
    pd, ph, pw = size
    d0 = torch.randint(0, d - pd + 1, (1,)).item()
    h0 = torch.randint(0, h - ph + 1, (1,)).item()
    w0 = torch.randint(0, w - pw + 1, (1,)).item()
    volume_patch = volume[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    label_patch = label[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    return volume_patch, label_patch


def evaluate(model, val_loader, loss_fn, device):
    # runs the model WITHOUT updating any weights -- just measuring
    model.eval()  # tells layers like dropout/batchnorm "we're checking, not learning" (harmless here, good habit)
    total_loss = 0.0
    steps = 0
    with torch.no_grad():  # don't bother calculating gradients -- we're not training right now
        for images, labels in val_loader:
            images, labels = crop_patch(images, labels, size=(32, 128, 128))
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = loss_fn(output, labels)
            total_loss += loss.item()
            steps += 1
    model.train()  # switch back to training mode for the next epoch
    return total_loss / steps


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data_dir = "data/sample_ct/OrganSegmentations"

    with open("data/split.json") as f:
        split = json.load(f)

    train_files = [Path(data_dir) / name for name in split["train"]]
    val_files = [Path(data_dir) / name for name in split["val"]]
    # split["test"] deliberately not loaded here -- stays untouched until final evaluation

    train_dataset = OrganDataset(data_dir, file_list=train_files)
    val_dataset = OrganDataset(data_dir, file_list=val_files)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)  # no need to shuffle for evaluation

    model = SimpleUNet().to(device)

    # NOTE: still unweighted for now -- see Lesson 24, class imbalance is real
    # (background dominates every scan; Bladder/Brain are comparatively rare).
    # A proper fix is class weights or Dice loss -- flagged for a future lesson,
    # not solved yet, so this run is not the final word on model quality.
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    epochs = 5
    best_val_loss = float("inf")

    for epoch in range(epochs):
        epoch_losses = []

        for images, labels in train_loader:
            images, labels = crop_patch(images, labels, size=(32, 128, 128))
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = loss_fn(output, labels)
            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        avg_train_loss = sum(epoch_losses) / len(epoch_losses)
        avg_val_loss = evaluate(model, val_loader, loss_fn, device)

        print(f"Epoch {epoch+1}/{epochs} -- train loss: {avg_train_loss:.4f} | val loss: {avg_val_loss:.4f}")

        # always keep the most recent model
        torch.save(model.state_dict(), "models/last_model.pth")

        # separately, keep the BEST model seen so far, based on validation loss
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "models/best_model.pth")
            print(f"  -> new best model saved (val loss {avg_val_loss:.4f})")