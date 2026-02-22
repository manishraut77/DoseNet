from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _best_group_count(num_channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, num_channels), 0, -1):
        if num_channels % groups == 0:
            return groups
    return 1


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm = nn.GroupNorm(_best_group_count(out_channels), out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.block1 = ConvNormAct3D(in_channels, out_channels, stride=stride)
        self.block2 = ConvNormAct3D(out_channels, out_channels, stride=1)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_best_group_count(out_channels), out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = self.block1(x)
        x = self.dropout(self.block2(x))
        return F.silu(x + residual)


class UpBlock3D(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
        )
        self.fuse = ResidualBlock3D(out_channels + skip_channels, out_channels, stride=1, dropout=dropout)
        self.refine = ResidualBlock3D(out_channels, out_channels, stride=1, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.fuse(x)
        return self.refine(x)


class FiLMConditioner(nn.Module):
    """Maps tradeoff weights to feature modulation parameters."""

    def __init__(self, condition_dim: int, channels: int):
        super().__init__()
        hidden = max(32, channels // 2)
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, channels * 2),
        )

    def forward(self, condition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma_beta = self.net(condition)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        gamma = gamma[..., None, None, None]
        beta = beta[..., None, None, None]
        return gamma, beta


class DosePredictorUNet3D(nn.Module):
    """Residual 3D U-Net for OpenKBP dose prediction with optional tradeoff conditioning."""

    def __init__(
        self,
        roi_channels: int,
        base_channels: int = 28,
        dropout: float = 0.08,
        condition_dim: int = 2,
        use_conditioning: bool = True,
        decoder_dropout: float | None = 0.15,
    ):
        super().__init__()
        self.use_conditioning = use_conditioning
        enc_dropout = float(dropout)
        dec_dropout = enc_dropout if decoder_dropout is None else float(decoder_dropout)

        input_channels = 1 + roi_channels
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        self.stem = ResidualBlock3D(input_channels, c1, stride=1, dropout=enc_dropout)
        self.enc1 = ResidualBlock3D(c1, c2, stride=2, dropout=enc_dropout)
        self.enc2 = ResidualBlock3D(c2, c3, stride=2, dropout=enc_dropout)
        self.enc3 = ResidualBlock3D(c3, c4, stride=2, dropout=enc_dropout)

        self.bottleneck = nn.Sequential(
            ResidualBlock3D(c4, c4, stride=1, dropout=enc_dropout),
            ResidualBlock3D(c4, c4, stride=1, dropout=enc_dropout),
        )

        if use_conditioning:
            self.conditioner = FiLMConditioner(condition_dim=condition_dim, channels=c4)
        else:
            self.conditioner = None

        # Decoder dropout is intentionally stronger to support MC-dropout uncertainty.
        self.up2 = UpBlock3D(c4, c3, c3, dropout=dec_dropout)
        self.up1 = UpBlock3D(c3, c2, c2, dropout=dec_dropout)
        self.up0 = UpBlock3D(c2, c1, c1, dropout=dec_dropout)

        self.head = nn.Sequential(
            nn.Conv3d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_best_group_count(c1), c1),
            nn.SiLU(inplace=True),
            nn.Conv3d(c1, 1, kernel_size=1),
        )

    def _apply_condition(self, features: torch.Tensor, condition: torch.Tensor | None) -> torch.Tensor:
        if self.conditioner is None:
            return features

        if condition is None:
            b = features.shape[0]
            condition = torch.full((b, 2), 0.5, dtype=features.dtype, device=features.device)

        gamma, beta = self.conditioner(condition)
        return features * (1.0 + gamma) + beta

    def forward(
        self,
        ct: torch.Tensor,
        structure_masks: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = torch.cat([ct, structure_masks], dim=1)

        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        b = self.bottleneck(s3)
        b = self._apply_condition(b, condition)

        x = self.up2(b, s2)
        x = self.up1(x, s1)
        x = self.up0(x, s0)

        dose = self.head(x)
        return F.relu(dose)
