import torch
import torch.nn as nn


class SimpleBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        return x
if __name__ == "__main__":
    block = SimpleBlock()
    dummy_input = torch.randn(1, 1, 16, 64, 64)
    output = block(dummy_input)
    print("Input shape: ", dummy_input.shape)
    print("Output shape:", output.shape)


