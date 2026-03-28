import torch
import torch.nn as nn

class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        
        # 1. ENCODER (Downsampling)
        # Takes 1 channel (grayscale spectrogram) and turns it into 16 feature maps
        self.enc1 = self.conv_block(1, 16)
        self.pool1 = nn.MaxPool2d(2) # Shrinks image by half
        
        self.enc2 = self.conv_block(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        
        # 2. BOTTLENECK
        self.bottleneck = self.conv_block(32, 64)
        
        # 3. DECODER (Upsampling)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2) # Doubles image size
        self.dec1 = self.conv_block(64, 32) # 32 from up1 + 32 from enc2 skip connection
        
        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(32, 16)
        
        # 4. OUTPUT LAYER
        # Sigmoid ensures every pixel in the output mask is between 0.0 and 1.0
        self.out = nn.Conv2d(16, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    # A helper function to build standard convolutional layers
    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Pass the data through the Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        # Pass through the Bottleneck
        b = self.bottleneck(p2)
        
        # Pass through Decoder WITH Skip Connections (cat = concatenate)
        d1 = self.up1(b)
        d1 = torch.cat((e2, d1), dim=1) # Connects the left side of the 'U' to the right side
        d1 = self.dec1(d1)
        
        d2 = self.up2(d1)
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.dec2(d2)
        
        # Final output mask
        out = self.sigmoid(self.out(d2))
        return out

# --- Diagnostic Test ---
if __name__ == "__main__":
    print("Initializing U-Net Model...")
    model = UNet()
    
    # We create a fake, random tensor to simulate a 256x256 spectrogram passing through
    dummy_spectrogram = torch.randn(1, 1, 256, 256)
    
    print("Pushing fake spectrogram through the network...")
    predicted_mask = model(dummy_spectrogram)
    
    print(f"Success! The model output a mask with shape: {predicted_mask.shape}")