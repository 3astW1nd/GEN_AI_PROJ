# src/models/unet.py
import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=15, stride=1, padding=7):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=padding),
            nn.BatchNorm1d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet1D(nn.Module):
    """
    1D U-Net for audio super-resolution on waveforms.
    Input:  [B, 1, T]  (low-res upsampled)
    Output: [B, 1, T]  (enhanced/high-res)
    """

    def __init__(self, in_channels=1, out_channels=1, base_channels=64):
        super().__init__()

        # Encoder
        self.enc1 = ConvBlock1D(in_channels, base_channels)
        self.down1 = nn.Conv1d(base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1)

        self.enc2 = ConvBlock1D(base_channels * 2, base_channels * 2)
        self.down2 = nn.Conv1d(base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1)

        self.enc3 = ConvBlock1D(base_channels * 4, base_channels * 4)
        self.down3 = nn.Conv1d(base_channels * 4, base_channels * 8, kernel_size=4, stride=2, padding=1)

        # Bottleneck
        self.bottleneck = ConvBlock1D(base_channels * 8, base_channels * 8)

        # Decoder
        self.up3 = nn.ConvTranspose1d(base_channels * 8, base_channels * 4, kernel_size=4, stride=2, padding=1)
        self.dec3 = ConvBlock1D(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose1d(base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1)
        self.dec2 = ConvBlock1D(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose1d(base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1)
        self.dec1 = ConvBlock1D(base_channels * 2, base_channels)

        self.final_conv = nn.Conv1d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        d3 = self.down3(e3)

        # Bottleneck
        b = self.bottleneck(d3)

        # Decoder with skip connections
        u3 = self.up3(b)
        # pad if needed to match encoder feature size
        if u3.size(-1) != e3.size(-1):
            diff = e3.size(-1) - u3.size(-1)
            u3 = nn.functional.pad(u3, (0, diff))
        u3 = torch.cat([u3, e3], dim=1)
        u3 = self.dec3(u3)

        u2 = self.up2(u3)
        if u2.size(-1) != e2.size(-1):
            diff = e2.size(-1) - u2.size(-1)
            u2 = nn.functional.pad(u2, (0, diff))
        u2 = torch.cat([u2, e2], dim=1)
        u2 = self.dec2(u2)

        u1 = self.up1(u2)
        if u1.size(-1) != e1.size(-1):
            diff = e1.size(-1) - u1.size(-1)
            u1 = nn.functional.pad(u1, (0, diff))
        u1 = torch.cat([u1, e1], dim=1)
        u1 = self.dec1(u1)

        out = self.final_conv(u1)
        return out
