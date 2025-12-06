import torchaudio
import torch
import librosa
import numpy as np

def load_audio(path, target_sr=48000):
    """Load audio and resample to target_sr."""
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0), target_sr

def downsample_audio(wav, orig_sr=48000, low_sr=16000):
    """Downsample audio."""
    return torchaudio.functional.resample(wav, orig_sr, low_sr)

def upsample_audio(wav, low_sr=16000, orig_sr=48000):
    """Upsample audio back to original sampling rate (naive baseline)."""
    return torchaudio.functional.resample(wav, low_sr, orig_sr)

def chunk_audio(wav, sr, chunk_sec=2.0):
    """Split audio into 2s (or chosen length) chunks."""
    chunk_len = int(chunk_sec * sr)
    chunks = []
    for i in range(0, len(wav) - chunk_len, chunk_len):
        chunks.append(wav[i:i+chunk_len])
    return chunks

def compute_spectrogram(wav, sr):
    """Return a log-magnitude spectrogram for EDA."""
    S = librosa.stft(wav.cpu().numpy(), n_fft=1024, hop_length=256)
    S_db = librosa.amplitude_to_db(np.abs(S), ref=np.max)
    return S_db
