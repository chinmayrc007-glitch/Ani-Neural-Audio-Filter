import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import os

# 1. Grab one of your mixed files
OUTPUT_DIR = "mixed_output"
test_files = os.listdir(OUTPUT_DIR)

if not test_files:
    print("[ERROR] No files found in mixed_output!")
    exit()

test_file_path = os.path.join(OUTPUT_DIR, test_files[0])
print(f"Loading {test_files[0]}...")

# Load the audio array
mixed_audio, sr = librosa.load(test_file_path, sr=16000)

# 2. THE MATH: Short-Time Fourier Transform (STFT)
# n_fft is the window size, hop_length is how far we slide the window
print("Running Fourier Transform...")
stft_matrix = librosa.stft(mixed_audio, n_fft=512, hop_length=256)

# 3. Separate Magnitude (Volume) and Phase (Timing)
# We ONLY feed the magnitude to the AI. We save the phase for later.
magnitude, phase = librosa.magphase(stft_matrix)

print(f"Success! The 1D audio is now a 2D matrix with shape: {magnitude.shape}")

# 4. Visualize it! (Convert to Decibels just so it looks clearer on the graph)
magnitude_db = librosa.amplitude_to_db(magnitude, ref=np.max)

plt.figure(figsize=(10, 6))
librosa.display.specshow(magnitude_db, sr=sr, hop_length=256, x_axis='time', y_axis='linear')
plt.colorbar(format="%+2.0f dB")
plt.title("Spectrogram of Mixed Audio (What the AI will 'see')")
plt.tight_layout()
plt.show()