# src/losses/audio_losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleSTFTLoss(nn.Module):
    """
    Multi-scale STFT loss: magnitude + log-magnitude differences
    between predicted and target waveforms.
    """

    def __init__(self, fft_sizes=(1024, 2048, 512), hop_sizes=(256, 512, 128), win_lengths=(1024, 2048, 512)):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes) == len(win_lengths)
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def stft_mag(self, x, fft_size, hop_size, win_length):
        window = torch.hann_window(win_length).to(x.device)
        X = torch.stft(
            x,
            n_fft=fft_size,
            hop_length=hop_size,
            win_length=win_length,
            window=window,
            center=True,
            return_complex=True,
        )
        mag = torch.abs(X)
        return mag

    def forward(self, pred, target):
        # pred, target: [B, 1, T]
        pred = pred.squeeze(1)
        target = target.squeeze(1)

        total_mag_loss = 0.0
        total_logmag_loss = 0.0

        for fft_size, hop_size, win_length in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            pred_mag = self.stft_mag(pred, fft_size, hop_size, win_length)
            target_mag = self.stft_mag(target, fft_size, hop_size, win_length)

            mag_loss = F.l1_loss(pred_mag, target_mag)
            logmag_loss = F.l1_loss(torch.log(pred_mag + 1e-7), torch.log(target_mag + 1e-7))

            total_mag_loss += mag_loss
            total_logmag_loss += logmag_loss

        return total_mag_loss + total_logmag_loss


class AudioSRLoss(nn.Module):
    """
    Combined time-domain L1 + multi-scale STFT loss.
    """

    def __init__(self, lambda_stft=1.0):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.stft = MultiScaleSTFTLoss()
        self.lambda_stft = lambda_stft

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_stft = self.stft(pred, target)
        loss = loss_l1 + self.lambda_stft * loss_stft
        return loss, {"l1": loss_l1.item(), "stft": loss_stft.item()}
