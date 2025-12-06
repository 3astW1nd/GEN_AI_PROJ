import sys
import os
import random
import torch
from torch.utils.data import Dataset

# --- FIX: Add project root to system path for imports ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, "../../"))
if project_root not in sys.path:
    sys.path.append(project_root)
# --------------------------------------------------------

from src.utils.audio_utils import load_audio, downsample_audio, upsample_audio

class VCTKAudioDataset(Dataset):
    def __init__(self, root_dir, high_sr=48000, low_sr=16000, chunk_sec=2.0, is_train=True):
        """
        Args:
            root_dir (str): Path to VCTK folder.
            is_train (bool): If True, takes random crops. If False, takes center crop.
        """
        self.root_dir = root_dir
        self.high_sr = high_sr
        self.low_sr = low_sr
        self.chunk_sec = chunk_sec
        self.is_train = is_train
        
        # Calculate samples required for the chunk
        self.num_samples = int(high_sr * chunk_sec)

        # 1. Collect paths ONLY (Do not load audio yet)
        self.files = []
        
        if not os.path.exists(root_dir):
            print(f"WARNING: Directory not found {root_dir}")
        else:
            for speaker in os.listdir(root_dir):
                spk_path = os.path.join(root_dir, speaker)
                if os.path.isdir(spk_path):
                    for f in os.listdir(spk_path):
                        # FIX: VCTK is usually .flac, but checks both to be safe
                        if f.endswith(".flac") or f.endswith(".wav"):
                            self.files.append(os.path.join(spk_path, f))
        
        print(f"Dataset loaded: {len(self.files)} files found.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]
        
        # 1. Load the full high-res file
        # Note: load_audio returns (waveform, sr)
        wav, sr = load_audio(file_path) 
        
        # Ensure we are at the target high_sr (if the file isn't 48k already)
        if sr != self.high_sr:
            wav = downsample_audio(wav, sr, self.high_sr)

        # 2. Crop a chunk (Randomly or Center)
        # wav shape is [Channels, Time] -> e.g., [1, 240000]
        total_len = wav.shape[-1]
        
        if total_len < self.num_samples:
            # Padding if file is too short
            padding = self.num_samples - total_len
            wav = torch.nn.functional.pad(wav, (0, padding))
        elif total_len > self.num_samples:
            # Random Crop for training
            if self.is_train:
                start = random.randint(0, total_len - self.num_samples)
            else:
                # Center crop for validation
                start = (total_len - self.num_samples) // 2
            
            wav = wav[:, start : start + self.num_samples]

        # 3. Create Input (Low Res) and Target (High Res)
        # Input: Downsample to 16k, then Upsample back to 48k (to match dimensions)
        wav_low = downsample_audio(wav, self.high_sr, self.low_sr)
        wav_input = upsample_audio(wav_low, self.low_sr, self.high_sr)
        
        # Target: The original High Res crop
        wav_target = wav

        return wav_input.float(), wav_target.float()

# --- TEST BLOCK ---
# This runs only if you execute: python src/data/dataset.py
if __name__ == "__main__":
    # Update this path to your actual VCTK folder
    TEST_DIR = r"D:\DS_10283_3443\VCTK-Corpus-0.92\wav48_silence_trimmed"
    
    if os.path.exists(TEST_DIR):
        ds = VCTKAudioDataset(TEST_DIR, chunk_sec=1.0)
        
        if len(ds) > 0:
            inp, targ = ds[0]
            print(f"Success!")
            print(f"Input shape: {inp.shape}")   # Should be [1, 48000]
            print(f"Target shape: {targ.shape}") # Should be [1, 48000]
    else:
        print("Please set TEST_DIR to a valid folder to test.")