# 🎧 Ani: Neural Audio Noise Filter

An end-to-end Deep Learning pipeline that bridges core signal processing techniques with computer vision architectures to automatically isolate human speech and suppress background noise in audio waveforms.

## 🚀 Overview

This project treats audio noise reduction not as a standard 1D audio problem, but as a 2D image segmentation problem. By converting audio into mathematically dense spectrograms, we utilize a custom PyTorch U-Net architecture to generate a "noise-blocking mask," effectively filtering out unwanted frequencies while preserving the integrity of the human voice.

**Tech Stack:** `Python`, `PyTorch` (CUDA GPU Training), `Librosa`, `NumPy`, `Matplotlib`

---

## 🧠 The Architecture & Math

The pipeline operates in three distinct phases: Signal Processing, Neural Masking, and Waveform Reconstruction.

### Phase 1: Signal Processing (STFT)
Raw 1D audio waveforms are highly complex and difficult for neural networks to parse directly. We use the **Short-Time Fourier Transform (STFT)** to rip the signal apart into its constituent frequencies across time:

$$X(m, \omega) = \sum_{n=-\infty}^{\infty} x[n] w[n-m] e^{-j\omega n}$$

This generates a 2D matrix (Spectrogram) containing the Magnitude (volume) and Phase (timing). We feed only the Magnitude to the AI, saving the Phase for later reconstruction.

### Phase 2: Deep Learning (The PyTorch U-Net)
The U-Net architecture is specifically chosen for its ability to understand both deep, abstract context and highly localized, pixel-perfect details.

1. **The Encoder:** Uses convolutional layers and max-pooling to compress the 256x256 spectrogram, learning the deep "shape" of human vocal cords versus random static.
2. **The Bottleneck:** The absolute lowest dimensional representation of the audio.
3. **The Decoder (with Skip Connections):** Upsamples the data back to its original 256x256 size. It uses skip connections to grab high-resolution details from the Encoder, ensuring the output is crisp.
4. **The Output:** A Sigmoid activation function maps every single "pixel" to a value between 0.0 (block this noise) and 1.0 (keep this voice), creating a binary-like Mask.

### Phase 3: Signal Reconstruction (ISTFT)
The network's predicted mask is multiplied against the original noisy spectrogram to isolate the clean speech. We then mathematically recombine this cleaned magnitude with the original Phase data using an **Inverse STFT** to rebuild a listenable, clean `.wav` audio file.

---

## 📂 Project Structure

```text
Audio_AI_Project/
│
├── dataset_mixer.py        # Generates synthetic noisy training data
├── spectrogram_tester.py   # Visualizes STFT math and frequency matrices
├── unet_model.py           # The core PyTorch Neural Network architecture
├── train_tester.py         # Local CPU micro-training loop for debugging
├── Colab_Training.ipynb    # Full-scale GPU training loop with DataLoader
└── README.md