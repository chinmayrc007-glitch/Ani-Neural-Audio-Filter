import torch
import torch.nn as nn
import torch.optim as optim
import librosa
import numpy as np
import os

# Import the U-Net we just built!
from unet_model import UNet

print("Setting up the Micro-Training Loop...")

# 1. Load data
CLEAN_DIR = "clean_speech"
NOISE_FILE = "noise.mp3"

# Grab just ONE clean file for this test
valid_ext = ('.wav', '.mp3', '.flac', '.ogg')
clean_files = []
for root, dirs, files in os.walk(CLEAN_DIR):
    for file in files:
        if file.lower().endswith(valid_ext):
            clean_files.append(os.path.join(root, file))

clean_voice, _ = librosa.load(clean_files[0], sr=16000, duration=3.0) # Just 3 seconds
long_noise, _ = librosa.load(NOISE_FILE, sr=16000)

# Mix them
noise_chunk = long_noise[:len(clean_voice)]
mixed_audio = clean_voice + (0.5 * noise_chunk)

# 2. Convert to Spectrograms (The Math)
stft_mixed = librosa.stft(mixed_audio, n_fft=512, hop_length=256)
stft_clean = librosa.stft(clean_voice, n_fft=512, hop_length=256)

mag_mixed, _ = librosa.magphase(stft_mixed)
mag_clean, _ = librosa.magphase(stft_clean)

# 3. Convert to PyTorch Tensors and shape them correctly [Batch, Channel, Height, Width]
# We crop the width to exactly 256 frames to match our U-Net test
tensor_mixed = torch.FloatTensor(mag_mixed[:256, :256]).unsqueeze(0).unsqueeze(0)
tensor_clean = torch.FloatTensor(mag_clean[:256, :256]).unsqueeze(0).unsqueeze(0)
# 4. Initialize the AI Brain
model = UNet()
optimizer = optim.Adam(model.parameters(), lr=0.001) # The algorithm that updates the weights
criterion = nn.MSELoss() # Mean Squared Error (calculates how wrong the AI is)

print("\n--- Starting Training (100 Epochs) ---")
# 5. THE LOOP
for epoch in range(1, 101):
    optimizer.zero_grad() # Clear old math
    
    # Pass noisy spectrogram into U-Net to get the Mask
    predicted_mask = model(tensor_mixed)
    
    # Multiply Mask * Noisy Spectrogram to attempt to isolate the voice
    predicted_clean = tensor_mixed * predicted_mask
    
    # Calculate how far off our prediction is from the actual clean spectrogram
    loss = criterion(predicted_clean, tensor_clean)
    
    # Backpropagation (The AI learns from its mistakes)
    loss.backward()
    optimizer.step()
    
    # Print the loss every 10 steps so we can watch it learn
    if epoch % 10 == 0:
        print(f"Epoch {epoch}/100 | Loss (Error): {loss.item():.6f}")

print("\nTraining Complete! Saving the baby AI's brain...")
torch.save(model.state_dict(), "micro_trained_unet.pth")
print("Saved to 'micro_trained_unet.pth'")