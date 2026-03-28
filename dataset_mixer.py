import librosa
import soundfile as sf
import numpy as np
import os
import random

# Define folders and files
CLEAN_DIR = "clean_speech"
OUTPUT_DIR = "mixed_output"
NOISE_FILE = "noise.mp3" 

# 1. Check if core paths exist
if not os.path.exists(CLEAN_DIR):
    print(f"[ERROR] Could not find the '{CLEAN_DIR}' folder.")
    exit()
    
if not os.path.exists(NOISE_FILE):
    print(f"[ERROR] Could not find '{NOISE_FILE}'. Make sure it is right next to this script!")
    exit()

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# 2. THE FIX: Aggressively search all sub-folders for audio files
print(f"Scanning '{CLEAN_DIR}' and all its sub-folders for audio...")
valid_ext = ('.wav', '.mp3', '.flac', '.ogg')
clean_file_paths = []

for root, dirs, files in os.walk(CLEAN_DIR):
    for file in files:
        if file.lower().endswith(valid_ext):
            # Save the exact path to where the file is buried
            clean_file_paths.append(os.path.join(root, file))

if not clean_file_paths:
    print(f"[ERROR] Still no audio files found anywhere inside '{CLEAN_DIR}'!")
    exit()

print(f"Success! Found {len(clean_file_paths)} clean voices. Loading the background noise...")

# 3. Load the long noise track into memory
long_noise, sr = librosa.load(NOISE_FILE, sr=16000)

print("\nStarting batch mixing for 10 files...\n")
NUM_FILES_TO_MIX = 10

for i in range(min(NUM_FILES_TO_MIX, len(clean_file_paths))):
    try:
        # Pick a random buried file path
        clean_path = random.choice(clean_file_paths)
        
        # Load the clean voice
        clean_voice, _ = librosa.load(clean_path, sr=16000)
        
        voice_length = len(clean_voice)
        noise_length = len(long_noise)
        
        # Chop a random piece of the noise track
        if noise_length > voice_length:
            max_start = noise_length - voice_length
            random_start = random.randint(0, max_start)
            noise_chunk = long_noise[random_start : random_start + voice_length]
        else:
            noise_chunk = np.tile(long_noise, int(np.ceil(voice_length / noise_length)))[:voice_length]
            
        # Mix them! 
        mixed_audio = clean_voice + (0.5 * noise_chunk)
        
        # Save it
        out_name = f"mixed_{i+1}.wav"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        sf.write(out_path, mixed_audio, sr)
        
        # Get just the filename (not the whole path) for a cleaner print statement
        just_the_filename = os.path.basename(clean_path)
        print(f"[SUCCESS] Created {out_name} (Voice: {just_the_filename})")
        
    except Exception as e:
        print(f"[ERROR] Failed on file {i+1}: {e}")

print("\nDone! Check your 'mixed_output' folder.")