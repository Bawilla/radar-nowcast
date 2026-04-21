"""
Small U-Net for radar nowcasting.

Architecture:
  Encoder: 3 down-blocks (Conv→BN→ReLU ×2, then MaxPool)
  Bottleneck: 2× Conv→BN→ReLU
  Decoder: 3 up-blocks (Upsample + skip + Conv→BN→ReLU ×2)
  Head: 1×1 Conv → Sigmoid (output in [0,1], same scale as input)

Input:  (B, in_steps, H, W)  — treated as in_steps channels
Output: (B, out_steps, H, W)

~1.4M parameters with base_channels=32.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class _Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = _DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class _Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = _DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # Pad if spatial dims don't match exactly (when input H/W not divisible by 8)
        dy = skip.shape[2] - x.shape[2]
        dx = skip.shape[3] - x.shape[3]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class UNet(nn.Module):
    """
    Small U-Net nowcaster.

    Args:
        in_steps:      number of input time steps (= input channels).
        out_steps:     number of output time steps (= output channels).
        base_channels: channel width at first encoder layer (doubles each level).
    """

    def __init__(self, in_steps: int = 12, out_steps: int = 6, base_channels: int = 32):
        super().__init__()
        C = base_channels

        self.inc = _DoubleConv(in_steps, C)
        self.down1 = _Down(C, C * 2)
        self.down2 = _Down(C * 2, C * 4)
        self.down3 = _Down(C * 4, C * 8)

        self.bottleneck = _DoubleConv(C * 8, C * 8)

        self.up1 = _Up(C * 8, C * 4, C * 4)
        self.up2 = _Up(C * 4, C * 2, C * 2)
        self.up3 = _Up(C * 2, C, C)

        self.head = nn.Sequential(
            nn.Conv2d(C, out_steps, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_steps, H, W)
        s0 = self.inc(x)       # (B, C,   H,   W)
        s1 = self.down1(s0)    # (B, 2C,  H/2, W/2)
        s2 = self.down2(s1)    # (B, 4C,  H/4, W/4)
        s3 = self.down3(s2)    # (B, 8C,  H/8, W/8)
        b  = self.bottleneck(s3)
        u1 = self.up1(b, s2)
        u2 = self.up2(u1, s1)
        u3 = self.up3(u2, s0)
        return self.head(u3)   # (B, out_steps, H, W)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = UNet(in_steps=12, out_steps=6, base_channels=32)
    print(f"Parameters: {count_parameters(model):,}")
    dummy = torch.zeros(2, 12, 256, 256)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # expect (2, 6, 256, 256)
