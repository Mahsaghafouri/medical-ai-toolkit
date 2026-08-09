import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F

from model import SimpleUNet
from organ_dataset import OrganDataset
from class_map import NUM_CLASSES, CLASS_MAP


def crop_patch(volume, label, size=(32, 128, 128), foreground_prob=0.5):
    d, h, w = volume.shape[-3:]
    pd, ph, pw = size

    use_foreground = torch.rand(1).item() < foreground_prob
    foreground_coords = torch.nonzero(label[0] > 0) if use_foreground else None

    if use_foreground and len(foreground_coords) > 0:
        idx = torch.randint(0, len(foreground_coords), (1,)).item()
        center = foreground_coords[idx]
        cd, ch, cw = center[0].item(), center[1].item(), center[2].item()

        d0 = min(max(cd - pd // 2, 0), max(d - pd, 0))
        h0 = min(max(ch - ph // 2, 0), max(h - ph, 0))
        w0 = min(max(cw - pw // 2, 0), max(w - pw, 0))
    else:
        d0 = torch.randint(0, d - pd + 1, (1,)).item()
        h0 = torch.randint(0, h - ph + 1, (1,)).item()
        w0 = torch.randint(0, w - pw + 1, (1,)).item()

    volume_patch = volume[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    label_patch = label[..., d0:d0+pd, h0:h0+ph, w0:w0+pw]
    return volume_patch, label_patch


def dice_loss(output, target, num_classes, class_weights, smooth=1e-5):
    # Uses soft probabilities (not argmax) so this stays differentiable.
    # NOTE (known, honest tradeoff): if a class is absent from this specific
    # crop, its dice term computes as smooth/smooth = 1.0 -- a "perfect"
    # score by default for an absent class. Standard behavior for smoothed
    # Dice loss, not a bug -- just worth knowing.
    probs = F.softmax(output, dim=1)

    target_onehot = F.one_hot(target, num_classes=num_classes)
    target_onehot = target_onehot.permute(0, 4, 1, 2, 3).float()

    dims = (0, 2, 3, 4)
    intersection = torch.sum(probs * target_onehot, dims)
    cardinality = torch.sum(probs + target_onehot, dims)

    dice_per_class = (2. * intersection + smooth) / (cardinality + smooth)

    # weighted average -- same class_weights used by Cross-Entropy, so both
    # halves of the combined loss agree on which classes matter (Lesson 36 fix)
    weighted_dice = (dice_per_class * class_weights).sum() / class_weights.sum()
    return 1 - weighted_dice


class DiceCELoss(nn.Module):
    def __init__(self, class_weights, num_classes):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.class_weights = class_weights
        self.num_classes = num_classes

    def forward(self, output, target):
        ce_loss = self.ce(output, target)
        d_loss = dice_loss(output, target, self.num_classes, self.class_weights)
        return ce_loss + d_loss


def evaluate(model, val_loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = crop_patch(images, labels, size=(32, 128, 128), foreground_prob=0.0)
            images, labels = images.to(device), labels.to(device)
            output = model(images)
            loss = loss_fn(output, labels)
            total_loss += loss.item()
            steps += 1
    model.train()
    return total_loss / steps


def evaluate_dice(model, val_loader, device, num_classes, class_names):
    model.eval()
    class_totals = {c: {"overlap": 0, "pred_size": 0, "true_size": 0} for c in range(num_classes)}

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = crop_patch(images, labels, size=(32, 128, 128), foreground_prob=0.0)
            images, labels = images.to(device), labels.to(device)

            output = model(images)
            predicted_classes = torch.argmax(output, dim=1)

            for class_id in range(num_classes):
                pred_mask = (predicted_classes == class_id)
                true_mask = (labels == class_id)

                class_totals[class_id]["overlap"] += (pred_mask & true_mask).sum().item()
                class_totals[class_id]["pred_size"] += pred_mask.sum().item()
                class_totals[class_id]["true_size"] += true_mask.sum().item()

    model.train()

    print("\nPer-class Dice scores (whole validation set):")
    dice_scores = []
    for class_id in range(num_classes):
        overlap = class_totals[class_id]["overlap"]
        pred_size = class_totals[class_id]["pred_size"]
        true_size = class_totals[class_id]["true_size"]

        if pred_size + true_size == 0:
            print(f"  {class_names[class_id]}: not present in validation set, skipped")
            continue

        dice = (2 * overlap) / (pred_size + true_size)
        dice_scores.append(dice)
        print(f"  {class_names[class_id]}: {dice:.4f}")

    mean_dice = sum(dice_scores) / len(dice_scores)
    print(f"\nMean Dice across classes: {mean_dice:.4f}")
    return mean_dice


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    data_dir = "data/sample_ct/OrganSegmentations"

    with open("data/split.json") as f:
        split = json.load(f)

    train_files = [Path(data_dir) / name for name in split["train"]]
    val_files = [Path(data_dir) / name for name in split["val"]]

    train_dataset = OrganDataset(data_dir, file_list=train_files)
    val_dataset = OrganDataset(data_dir, file_list=val_files)
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    model = SimpleUNet().to(device)

    class_weights = torch.tensor([0.159, 6.837, 20.000, 3.745, 20.000, 4.278, 20.000]).to(device)
    loss_fn = DiceCELoss(class_weights, NUM_CLASSES)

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

        torch.save(model.state_dict(), "models/last_model.pth")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "models/best_model.pth")
            print(f"  -> new best model saved (val loss {avg_val_loss:.4f})")

    model.load_state_dict(torch.load("models/best_model.pth"))
    print("\nLoaded best_model.pth for final evaluation")

    class_names = [CLASS_MAP[i] for i in range(NUM_CLASSES)]
    evaluate_dice(model, val_loader, device, NUM_CLASSES, class_names)