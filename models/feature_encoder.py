"""
RAFT-style Feature Encoder and Context Encoder.

These modules extract multi-scale features from image pairs using a ResNet backbone.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Callable


class ResidualBlock(nn.Module):
    """Residual block with optional stride and normalization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        norm_fn: str = 'instance',
        dropout: float = 0.0,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, padding=1, stride=stride
        )
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1
        )

        if norm_fn == 'instance':
            self.norm1 = nn.InstanceNorm2d(out_channels, affine=True)
            self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        elif norm_fn == 'batch':
            self.norm1 = nn.BatchNorm2d(out_channels)
            self.norm2 = nn.BatchNorm2d(out_channels)
        elif norm_fn == 'group':
            self.norm1 = nn.GroupNorm(8, out_channels)
            self.norm2 = nn.GroupNorm(8, out_channels)
        else:
            raise ValueError(f"Unknown norm function: {norm_fn}")

        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.InstanceNorm2d(out_channels, affine=True) if norm_fn == 'instance'
                else (nn.BatchNorm2d(out_channels) if norm_fn == 'batch'
                      else nn.GroupNorm(8, out_channels))
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = self.dropout(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class FeatureEncoder(nn.Module):
    """
    RAFT-style feature encoder.

    Extracts features from image pairs at 1/8 resolution using a ResNet backbone.
    """

    def __init__(
        self,
        output_dim: int = 256,
        norm_fn: str = 'instance',
        dropout: float = 0.0,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.norm_fn = norm_fn
        self.dropout = dropout

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)

        if norm_fn == 'instance':
            self.norm1 = nn.InstanceNorm2d(64, affine=True)
        elif norm_fn == 'batch':
            self.norm1 = nn.BatchNorm2d(64)
        elif norm_fn == 'group':
            self.norm1 = nn.GroupNorm(8, 64)
        else:
            raise ValueError(f"Unknown norm function: {norm_fn}")

        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)

        self.conv_out = nn.Conv2d(256, output_dim, kernel_size=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int = 1
    ) -> nn.Sequential:
        layers = [
            ResidualBlock(
                in_channels, out_channels, stride=stride,
                norm_fn=self.norm_fn, dropout=self.dropout
            )
        ]
        for _ in range(1, blocks):
            layers.append(
                ResidualBlock(
                    out_channels, out_channels, stride=1,
                    norm_fn=self.norm_fn, dropout=self.dropout
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input images.

        Args:
            x: Input tensor of shape (B, 3, H, W) or (B, 6, H, W) for image pairs.

        Returns:
            Feature tensor of shape (B, output_dim, H/8, W/8).

        Stride schedule (total ×8):
            conv1   stride=2  → H/2
            layer1  stride=1  → H/2
            layer2  stride=2  → H/4
            layer3  stride=2  → H/8
        """
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        # NOTE: no max_pool here — that extra stride-2 step would push resolution
        # to H/16 instead of the intended H/8.

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.conv_out(x)

        return x


class ContextEncoder(nn.Module):
    """
    Context encoder for extracting spatial context from a single frame.

    Same architecture as FeatureEncoder but uses batch normalization.
    """

    def __init__(
        self,
        output_dim: int = 128,
        norm_fn: str = 'batch',
        dropout: float = 0.0,
    ):
        super().__init__()

        self.output_dim = output_dim
        self.norm_fn = norm_fn
        self.dropout = dropout

        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)

        if norm_fn == 'instance':
            self.norm1 = nn.InstanceNorm2d(64, affine=True)
        elif norm_fn == 'batch':
            self.norm1 = nn.BatchNorm2d(64)
        elif norm_fn == 'group':
            self.norm1 = nn.GroupNorm(8, 64)
        else:
            raise ValueError(f"Unknown norm function: {norm_fn}")

        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, 64, 3, stride=1)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)

        self.conv_out = nn.Conv2d(256, output_dim, kernel_size=1)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int = 1
    ) -> nn.Sequential:
        layers = [
            ResidualBlock(
                in_channels, out_channels, stride=stride,
                norm_fn=self.norm_fn, dropout=self.dropout
            )
        ]
        for _ in range(1, blocks):
            layers.append(
                ResidualBlock(
                    out_channels, out_channels, stride=1,
                    norm_fn=self.norm_fn, dropout=self.dropout
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract context features from a single image.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            Context feature tensor of shape (B, output_dim, H/8, W/8).
        """
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        # NOTE: no max_pool here — same reason as FeatureEncoder; extra stride-2
        # would push resolution to H/16 instead of the intended H/8.

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        x = self.conv_out(x)

        return x
