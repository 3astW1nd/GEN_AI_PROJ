import os
import random
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import torchaudio
from tqdm import tqdm
import sys
import torch 

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)
# ----------------------------------------------

from src.utils.audio_utils import (
    load_audio, downsample_audio, upsample_audio, compute_spectrogram
)

SAVE = "experiments/eda/"
os.makedirs(SAVE, exist_ok=True)

# ---------------------------------------------
# CONFIG
# ---------------------------------------------
DATASET_ROOT = r"D:/DS_10283_3443/VCTK-Corpus-0.92/wav48_silence_trimmed"
HIGH_SR = 48000
LOW_SR = 16000
CHUNK_SEC = 2.0

# ---------------------------------------------
# HELPERS
# ---------------------------------------------
def plot_waveform(wav, sr, title, out):
    plt.figure(figsize=(10, 3))
    librosa.display.waveshow(wav.numpy(), sr=sr)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()

def plot_spectrogram(wav, sr, title, out):
    S_db = compute_spectrogram(wav, sr)
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(S_db, x_axis="time", y_axis="log", sr=sr)
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out)
    plt.close()

# ---------------------------------------------
# STEP 1 — Basic Dataset Inspection
# ---------------------------------------------
print("Scanning speakers and files...")

speakers = os.listdir(DATASET_ROOT)
speakers = [s for s in speakers if s.startswith("p")]

num_files = 0
durations = []

for spk in speakers:
    spk_path = os.path.join(DATASET_ROOT, spk)
    for f in os.listdir(spk_path):
        if f.endswith(".wav"):
            path = os.path.join(spk_path, f)
            wav, sr = torchaudio.load(path)
            durations.append(wav.shape[1] / sr)
            num_files += 1

print(f"Total speakers: {len(speakers)}")
print(f"Total audio files: {num_files}")

plt.figure(figsize=(6,4))
plt.hist(durations, bins=40, color="steelblue")
plt.title("Distribution of Audio Durations (Seconds)")
plt.xlabel("Duration (s)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(SAVE + "duration_distribution.png")
plt.close()

# ---------------------------------------------
# STEP 2 — Pick a random file for detailed EDA
# ---------------------------------------------
random.seed(42)
sample_spk = random.choice(speakers)
sample_file = random.choice(os.listdir(os.path.join(DATASET_ROOT, sample_spk)))
sample_path = os.path.join(DATASET_ROOT, sample_spk, sample_file)

print("Sample file for EDA:", sample_path)

wav_high, sr = load_audio(sample_path, HIGH_SR)
wav_low  = downsample_audio(wav_high, HIGH_SR, LOW_SR)
wav_low_up = upsample_audio(wav_low, LOW_SR, HIGH_SR)

# ---------------------------------------------
# STEP 3 — Waveform Comparison
# ---------------------------------------------
plot_waveform(wav_high, HIGH_SR, "High-Resolution Waveform", SAVE+"wave_high.png")
plot_waveform(wav_low_up, HIGH_SR, "Low→Upsampled Waveform", SAVE+"wave_low_up.png")

# ---------------------------------------------
# STEP 4 — Spectrogram Comparison
# ---------------------------------------------
plot_spectrogram(wav_high, HIGH_SR, "High-Resolution Spectrogram", SAVE+"spec_high.png")
plot_spectrogram(wav_low_up, HIGH_SR, "Low→Upsampled Spectrogram", SAVE+"spec_low_up.png")

# ---------------------------------------------
# STEP 5 — Frequency Energy Comparison
# ---------------------------------------------
print("Computing frequency-domain comparison...")

def compute_energy(wav, sr):
    S = np.abs(librosa.stft(wav.numpy(), n_fft=1024, hop_length=256))
    energy = S.mean(axis=1)
    return energy

energy_high = compute_energy(wav_high, HIGH_SR)
energy_low_up = compute_energy(wav_low_up, HIGH_SR)

plt.figure(figsize=(10,4))
plt.plot(energy_high, label="High-Res", linewidth=2)
plt.plot(energy_low_up, label="Low→Upsampled", linestyle="--")
plt.title("Average Frequency Energy")
plt.xlabel("Frequency Bin")
plt.ylabel("Energy")
plt.legend()
plt.tight_layout()
plt.savefig(SAVE + "frequency_energy.png")
plt.close()

# ---------------------------------------------
# STEP 6 — SNR between low-upsampled and high
# ---------------------------------------------
def compute_snr(clean, noisy):
    noise = clean - noisy
    snr = 10 * torch.log10(clean.pow(2).mean() / noise.pow(2).mean())
    return snr.item()

snr_value = compute_snr(wav_high, wav_low_up)

with open(SAVE + "snr.txt", "w") as f:
    f.write(f"SNR between low_upsampled and high: {snr_value:.3f} dB\n")

print(f"SNR saved: {snr_value:.3f} dB")

# ---------------------------------------------
print("Full EDA complete! Check experiments/eda/ folder.")
