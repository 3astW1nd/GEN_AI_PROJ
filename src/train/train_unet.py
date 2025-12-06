# src/train/train_unet.py
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torch import optim

# ----- FIXED PROJECT PATH HANDLING -----
current_dir = os.path.dirname(os.path.abspath(__file__))        # → .../src/train
project_root = os.path.abspath(os.path.join(current_dir, "..", ".."))  # → .../project_root
src_path = os.path.join(project_root, "src")

if src_path not in sys.path:
    sys.path.append(src_path)

# Now imports work cleanly
from data.dataset import VCTKAudioDataset
from model.unet import UNet1D
from losses.audio_losses import AudioSRLoss
from utils.training import save_checkpoint, count_parameters
from utils.audio_utils import downsample_audio, upsample_audio


def get_dataloaders(
    root_dir,
    high_sr=48000,
    low_sr=16000,
    chunk_sec=2.0,
    batch_size=8,
    val_split=0.1,
):
    dataset = VCTKAudioDataset(
        root_dir=root_dir,
        high_sr=high_sr,
        low_sr=low_sr,
        chunk_sec=chunk_sec,
    )

    n_total = len(dataset)
    n_val = int(val_split * n_total)
    n_train = n_total - n_val

    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, drop_last=False)

    return train_loader, val_loader


def train_unet():
    # ---------------- CONFIG ----------------
    DATA_ROOT = r"D:\DS_10283_3443\VCTK-Corpus-0.92\subset"  # or your project-relative path
    EXP_DIR = Path("experiments/unet")
    CHECKPOINT_DIR = EXP_DIR / "checkpoints"
    SAMPLE_DIR = EXP_DIR / "samples"
    os.makedirs(EXP_DIR, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(SAMPLE_DIR, exist_ok=True)

    HIGH_SR = 48000
    LOW_SR = 16000
    CHUNK_SEC = 2.0

    BATCH_SIZE = 8
    NUM_EPOCHS = 20  # you can reduce/increase
    LR = 2e-4
    VAL_EVERY = 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ---------------- DATA ----------------
    print("Loading dataset...")
    train_loader, val_loader = get_dataloaders(
        DATA_ROOT,
        high_sr=HIGH_SR,
        low_sr=LOW_SR,
        chunk_sec=CHUNK_SEC,
        batch_size=BATCH_SIZE,
        val_split=0.1,
    )

    # ---------------- MODEL ----------------
    model = UNet1D(in_channels=1, out_channels=1, base_channels=64).to(device)
    print("Model parameters:", count_parameters(model))

    criterion = AudioSRLoss(lambda_stft=1.0)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")

    # ---------------- TRAIN LOOP ----------------
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_l1 = 0.0
        running_stft = 0.0

        start_time = time.time()

        for batch in train_loader:
            low, high = batch  # [B, T]
            low = low.to(device)     # already [B, 1, T]
            high = high.to(device)   # already [B, 1, T]


            optimizer.zero_grad()
            pred = model(low)

            loss, loss_dict = criterion(pred, high)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_l1 += loss_dict["l1"]
            running_stft += loss_dict["stft"]

        n_batches = len(train_loader)
        epoch_loss = running_loss / n_batches
        epoch_l1 = running_l1 / n_batches
        epoch_stft = running_stft / n_batches

        elapsed = time.time() - start_time
        print(f"[Epoch {epoch}/{NUM_EPOCHS}] "
              f"Train Loss: {epoch_loss:.4f} (L1: {epoch_l1:.4f}, STFT: {epoch_stft:.4f}) "
              f"Time: {elapsed:.1f}s")

        # ------------- VALIDATION -------------
        if epoch % VAL_EVERY == 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    low, high = batch
                    low = low.to(device)     # already [B, 1, T]
                    high = high.to(device)   # already [B, 1, T]

                    pred = model(low)
                    loss, _ = criterion(pred, high)
                    val_loss += loss.item()

            val_loss /= len(val_loader)
            print(f"  -> Val Loss: {val_loss:.4f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, epoch, CHECKPOINT_DIR / "unet_best.pt")
                print("  -> New best model saved.")

            # Always save last epoch too
            save_checkpoint(model, optimizer, epoch, CHECKPOINT_DIR / f"unet_epoch_{epoch}.pt")

            # Save a few audio samples for listening
            save_validation_samples(model, val_loader, SAMPLE_DIR, epoch, device, HIGH_SR)

    print("Training finished. Best val loss:", best_val_loss)


def save_validation_samples(model, val_loader, sample_dir, epoch, device, sample_rate):
    model.eval()
    os.makedirs(sample_dir, exist_ok=True)
    import torchaudio

    # take first batch only
    batch = next(iter(val_loader))
    low, high = batch
    low = low.to(device)     # already [B, 1, T]
    high = high.to(device)   # already [B, 1, T]


    with torch.no_grad():
        pred = model(low)

    # Save first 3 samples
    num_save = min(3, low.size(0))
    for i in range(num_save):
        fname_base = f"ep{epoch}_sample{i}"

        # detach & move to cpu
        low_i = low[i, 0].cpu()
        high_i = high[i, 0].cpu()
        pred_i = pred[i, 0].cpu()

        torchaudio.save(str(sample_dir / f"{fname_base}_low.wav"), low_i.unsqueeze(0), sample_rate)
        torchaudio.save(str(sample_dir / f"{fname_base}_high.wav"), high_i.unsqueeze(0), sample_rate)
        torchaudio.save(str(sample_dir / f"{fname_base}_pred.wav"), pred_i.unsqueeze(0), sample_rate)


if __name__ == "__main__":
    train_unet()
