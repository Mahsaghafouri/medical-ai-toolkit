import torch
from torch.utils.data import DataLoader
import torch.nn as nn

from model import SimpleUNet
from organ_dataset import OrganDataset

if __name__ == "__main__":
    dataset = OrganDataset("data/sample_ct/OrganSegmentations")
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    model = SimpleUNet()
    loss_fn = nn.CrossEntropyLoss()

    images, labels = next(iter(loader))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)

    output = model(images)
    print("Model output shape:", output.shape)

    loss = loss_fn(output, labels)
    print("Loss:", loss.item())