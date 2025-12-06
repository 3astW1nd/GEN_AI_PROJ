import sys
import os
import matplotlib
# Use 'Agg' backend to save images without trying to open a window (prevents errors on servers/Docker)
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import librosa.display
import numpy as np

# --- FIX 1: Add project root to system path ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)
# ----------------------------------------------

from src.utils.audio_utils import (
    load_audio, downsample_audio, upsample_audio, compute_spectrogram
)

# --- FIX 2: Save relative to Project Root ---
# This ensures images go to D:\gen_ai_project\audio_sr\experiments\eda\
SAVE_DIR = os.path.join(project_root, "experiments", "eda")
os.makedirs(SAVE_DIR, exist_ok=True)

def plot_waveform(wav, sr, title, file_name):
    """
    wav: Tensor [Channels, Time] or [Time]
    """
    plt.figure(figsize=(12, 3))
    
    # --- FIX 3: Robust Tensor to Numpy conversion ---
    # 1. detach/cpu: safe if tensor is on GPU or has gradients
    # 2. squeeze: removes channel dim if size is 1 (e.g. [1, 50000] -> [50000])
    wav_np = wav.detach().cpu().squeeze().numpy()
    
    librosa.display.waveshow(wav_np, sr=sr)
    plt.title(title)
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, file_name)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")

def plot_spectrogram(spec, sr, title, file_name):
    """
    spec: Tensor [Freq, Time] usually in DB scale
    """
    plt.figure(figsize=(10, 4))
    
    # Ensure spectrogram is numpy array
    if hasattr(spec, 'detach'):
        spec = spec.detach().cpu().numpy()
        
    librosa.display.specshow(spec, sr=sr, hop_length=256, x_axis='time', y_axis='log')
    plt.colorbar(format="%+2.f dB")
    plt.title(title)
    plt.tight_layout()
    
    save_path = os.path.join(SAVE_DIR, file_name)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    # --- FIX 4: Corrected File Extension (.flac) ---
    SAMPLE = r"D:\DS_10283_3443\VCTK-Corpus-0.92\wav48_silence_trimmed\p225\p225_001_mic1.flac"

    if not os.path.exists(SAMPLE):
        print(f"❌ File not found: {SAMPLE}")
    else:
        print("Processing audio...")
        wav_high, sr = load_audio(SAMPLE)
        wav_low = downsample_audio(wav_high, sr, 16000)
        wav_low_up = upsample_audio(wav_low, 16000, sr)

        # --- Waveforms ---
        plot_waveform(wav_high, sr, "High-Resolution Waveform", "wave_high.png")
        plot_waveform(wav_low_up, sr, "Low -> Upsampled Waveform", "wave_low_up.png")

        # --- Spectrograms ---
        # Note: We compute spectrogram here before passing to plot function
        # Assuming compute_spectrogram returns a Tensor or Numpy array in DB scale
        spec_high = compute_spectrogram(wav_high, sr)
        spec_low_up = compute_spectrogram(wav_low_up, sr)

        plot_spectrogram(spec_high, sr, "High-Resolution Spectrogram", "spec_high.png")
        plot_spectrogram(spec_low_up, sr, "Low -> Upsampled Spectrogram", "spec_low_up.png")

        print(f"\n✅ EDA complete! Check folder: {SAVE_DIR}")