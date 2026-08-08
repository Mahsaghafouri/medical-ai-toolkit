import torch
import torch.nn as nn
from class_map import NUM_CLASSES   # near the top, with the other imports

class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        skip = x                # save this BEFORE pooling — full detail, not yet shrunk
        x = self.pool(x)
        return x, skip


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x, skip):
        x = self.upsample(x)
        # Odd input sizes make pooling/upsampling slightly mismatched — force an exact match
        if x.shape[2:] != skip.shape[2:]:
            x = nn.functional.interpolate(x, size=skip.shape[2:])
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        x = self.relu(x)
        return x


class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = DownBlock(in_channels=1, out_channels=8)
        self.down2 = DownBlock(in_channels=8, out_channels=16)
        self.up1 = UpBlock(in_channels=16 + 16, out_channels=8)
        self.up2 = UpBlock(in_channels=8 + 8, out_channels=8)
        self.final_conv = nn.Conv3d(in_channels=8, out_channels=NUM_CLASSES, kernel_size=1)
    def forward(self, x):
        x, skip1 = self.down1(x)
        x, skip2 = self.down2(x)
        x = self.up1(x, skip2)
        x = self.up2(x, skip1)   # skip1, not skip2 — each skip used exactly once
        x = self.final_conv(x)
        return x


if __name__ == "__main__":
    model = SimpleUNet()
    dummy_input = torch.randn(1, 1, 16, 64, 64)
    output = model(dummy_input)
    print("Output shape:", output.shape)