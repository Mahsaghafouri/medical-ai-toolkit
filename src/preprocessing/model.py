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
        x = torch.cat([x, skip], dim=1)   # combine upsampled features with the saved detail
        x = self.conv(x)
        x = self.relu(x)
        return x
    

if __name__ == "__main__":
    down1 = DownBlock(in_channels=1, out_channels=8)
    down2 = DownBlock(in_channels=8, out_channels=16)
    up1 = UpBlock(in_channels=16 + 16, out_channels=8)
    up2 = UpBlock(in_channels=8 + 8, out_channels=8)
    final_conv = nn.Conv3d(in_channels=8, out_channels=6, kernel_size=1)   # <- new line, here

    dummy_input = torch.randn(1, 1, 16, 64, 64)

    x, skip1 = down1(dummy_input)
    print("After down1:", x.shape, "| skip1:", skip1.shape)

    x, skip2 = down2(x)
    print("After down2:", x.shape, "| skip2:", skip2.shape)

    x = up1(x, skip2)
    print("After up1:  ", x.shape)

# Notice up2 uses skip1, not skip2
    x = up2(x, skip1)
    print("After up2:  ", x.shape)
    x = final_conv(x)                                                     # <- and this line, here
    print("Final output:", x.shape)
    
