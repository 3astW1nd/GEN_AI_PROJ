import sys
import os

# --- FIX: Add project root to system path ---
# This fixes "ModuleNotFoundError: No module named 'src'"
current_dir = os.path.dirname(os.path.abspath(__file__)) # .../src/eval
project_root = os.path.abspath(os.path.join(current_dir, "../../")) # .../audio_sr
if project_root not in sys.path:
    sys.path.append(project_root)
# --------------------------------------------

import torchaudio
from src.utils.audio_utils import load_audio, downsample_audio, upsample_audio

# UPDATED: Added .flac extension
SAMPLE = r"D:\DS_10283_3443\VCTK-Corpus-0.92\wav48_silence_trimmed\p225\p225_001_mic1.flac"

# Check if file exists before running
if not os.path.exists(SAMPLE):
    print(f"❌ Error: File not found at {SAMPLE}")
    print("Please check that the file name and folder path are exactly correct.")
else:
    print(f"✅ Found file: {SAMPLE}")
    
    # 1. Load Audio
    wav_high, sr = load_audio(SAMPLE)
    
    # 2. Process
    wav_low = downsample_audio(wav_high, sr, 16000)
    wav_low_up = upsample_audio(wav_low, 16000, sr)

    # 3. Save Results
    # unsqueeze(0) adds the channel dimension [1, time] needed for saving
    torchaudio.save("high.wav", wav_high.unsqueeze(0), sr)
    torchaudio.save("low.wav", wav_low.unsqueeze(0), 16000)
    torchaudio.save("low_upsampled.wav", wav_low_up.unsqueeze(0), sr)

    print("Saved: high.wav, low.wav, low_upsampled.wav")