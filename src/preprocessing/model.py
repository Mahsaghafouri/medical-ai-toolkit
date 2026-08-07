import torch
import torch.nn as nn


 #class SimpleBlock(nn.Module):
     #def __init__(self):
         #super().__init__()
         #self.conv = nn.Conv3d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
         #self.relu = nn.ReLU()
         #self.pool = nn.MaxPool3d(kernel_size=2)

     #def forward(self, x):
         #x = self.conv(x)
         #x = self.relu(x)
         #x = self.pool(x)
         #return x

 #if __name__ == "__main__":
     #block = SimpleBlock()
     #dummy_input = torch.randn(1, 1, 16, 64, 64)
     #output = block(dummy_input)
     #print("Input shape: ", dummy_input.shape)
     #print("Output shape:", output.shape)

class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(x)
        x = self.pool(x)
        return x
    

class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        x = self.relu(x)
        return x
    

if __name__ == "__main__":
    down1 = DownBlock(in_channels=1, out_channels=8)
    down2 = DownBlock(in_channels=8, out_channels=16)
    up1 = UpBlock(in_channels=16, out_channels=8)

    
#ust to test the network.fake input = torch.randn(1, 1, 16, 64, 64)  # batch_size=1, channels=1, depth=16, height=64, width=64

    dummy_input = torch.randn(1, 1, 16, 64, 64)

    x = down1(dummy_input)
    print("After down1:", x.shape)

    x = down2(x)
    print("After down2:", x.shape)

    x = up1(x)
    print("After up1:  ", x.shape)
    