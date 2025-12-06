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
        root_dir: folder containing speakers p225, p226...
        """
        self.root_dir = root_dir
        self.high_sr = high_sr
        self.low_sr = low_sr
        self.chunk_sec = chunk_sec
        self.is_train = is_train

        # Number of samples per chunk
        self.num_samples = int(high_sr * chunk_sec)

        # Collect audio file paths
        self.files = []
        if not os.path.exists(root_dir):
            print(f"WARNING: Directory not found {root_dir}")
        else:
            for speaker in os.listdir(root_dir):
                spk_path = os.path.join(root_dir, speaker)
                if os.path.isdir(spk_path):
                    for f in os.listdir(spk_path):
                        if f.endswith(".wav") or f.endswith(".flac"):
                            self.files.append(os.path.join(spk_path, f))

        print(f"Dataset loaded: {len(self.files)} files found.")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        file_path = self.files[idx]

        # Load full high-res audio as [C, T]
        wav, sr = load_audio(file_path)

        # Guarantee shape [1, T]
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)

        # Resample to high_sr if needed
        if sr != self.high_sr:
            wav = downsample_audio(wav, sr, self.high_sr)

        total_len = wav.shape[-1]

        # --- Crop or pad ---
        if total_len < self.num_samples:
            pad_len = self.num_samples - total_len
            wav = torch.nn.functional.pad(wav, (0, pad_len))

        elif total_len > self.num_samples:
            if self.is_train:
                start = random.randint(0, total_len - self.num_samples)
            else:
                start = (total_len - self.num_samples) // 2

            wav = wav[:, start: start + self.num_samples]

        # --- Create low-res → upsampled input ---
        wav_low = downsample_audio(wav, self.high_sr, self.low_sr)  # [1, T_low]
        wav_input = upsample_audio(wav_low, self.low_sr, self.high_sr)  # [1, T]

        # --- Target is the high-res waveform ---
        wav_target = wav

        return wav_input.float(), wav_target.float()
        

# --- TEST BLOCK ---
if __name__ == "__main__":
    TEST_DIR = r"D:\DS_10283_3443\VCTK-Corpus-0.92\subset"

    if os.path.exists(TEST_DIR):
        ds = VCTKAudioDataset(TEST_DIR, chunk_sec=1.0)
        inp, targ = ds[0]
        print("Success!")
        print("Input shape:", inp.shape)
        print("Target shape:", targ.shape)
    else:
        print("Please set TEST_DIR to a valid folder to test.")
