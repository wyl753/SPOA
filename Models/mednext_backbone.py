from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(num_channels: int) -> nn.GroupNorm:
    """GroupNorm that is robust for small batch-size 3D training."""
    groups = min(8, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


def _extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in [
            "model_state_dict",
            "state_dict",
            "network_weights",
            "model",
            "net",
            "params",
        ]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        if all(isinstance(k, str) for k in checkpoint.keys()):
            tensor_values = [v for v in checkpoint.values() if torch.is_tensor(v)]
            if len(tensor_values) > 0:
                return checkpoint
    raise ValueError("Cannot extract state_dict from checkpoint.")


def _strip_common_prefixes(
    state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    prefixes = ["module.", "model.", "network.", "backbone."]
    new_state = {}
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        new_state[new_key] = value
    return new_state


def _filter_state_dict_for_model(
    model: nn.Module, state_dict: Dict[str, torch.Tensor], load_seg_head: bool = True
) -> Dict[str, torch.Tensor]:
    model_state = model.state_dict()
    filtered = {}
    skipped_shape = []
    skipped_head = []

    for k, v in state_dict.items():
        lk = k.lower()
        if not load_seg_head and any(
            s in lk
            for s in [
                "seg_head",
                "seg_heads",
                "out_conv",
                "final",
                "classifier",
                "cls_head",
            ]
        ):
            skipped_head.append(k)
            continue
        if k in model_state and tuple(model_state[k].shape) == tuple(v.shape):
            filtered[k] = v
        else:
            skipped_shape.append(k)

    if skipped_head:
        print(f"  skipped segmentation head keys: {len(skipped_head)}")
    if skipped_shape:
        print(f"  skipped unmatched keys: {len(skipped_shape)}")
        print(f"  first unmatched keys: {skipped_shape[:10]}")
    return filtered


def _load_pretrained_impl(
    model: nn.Module,
    checkpoint_path: str,
    load_seg_head: bool = True,
    strict: bool = False,
    verbose: bool = True,
) -> None:
    if checkpoint_path is None or str(checkpoint_path) == "":
        return
    checkpoint_path = str(checkpoint_path)
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _strip_common_prefixes(_extract_state_dict(checkpoint))
    state_dict = _filter_state_dict_for_model(
        model, state_dict, load_seg_head=load_seg_head
    )
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)

    if verbose:
        print(f"Loaded pretrained weights: {checkpoint_path}")
        print(f"  loaded keys: {len(state_dict)}")
        print(f"  missing keys: {len(missing)}")
        print(f"  unexpected keys: {len(unexpected)}")
        if len(missing) > 0:
            print(f"  first missing keys: {list(missing)[:10]}")
        if len(unexpected) > 0:
            print(f"  first unexpected keys: {list(unexpected)[:10]}")


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            _group_norm(out_ch),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = ConvNormAct(
            in_ch, out_ch, kernel_size=3, stride=stride, dropout=dropout
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            _group_norm(out_ch),
        )
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.shortcut = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _group_norm(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + self.shortcut(x))


class UpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.block = nn.Sequential(
            ResidualBlock3D(out_ch + skip_ch, out_ch, stride=1, dropout=dropout),
            ResidualBlock3D(out_ch, out_ch, stride=1, dropout=dropout),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x, size=skip.shape[2:], mode="trilinear", align_corners=False
            )
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class LayerNorm3d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        x = self.norm(x)
        return x.permute(0, 4, 1, 2, 3).contiguous()


class MedNeXtBlock3D(nn.Module):
    """ConvNeXt/MedNeXt-style residual block with depthwise 3D convolution."""

    def __init__(
        self, dim: int, expansion: int = 4, kernel_size: int = 7, dropout: float = 0.0
    ):
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = nn.Conv3d(
            dim, dim, kernel_size=kernel_size, padding=padding, groups=dim, bias=True
        )
        self.norm = LayerNorm3d(dim)
        self.pwconv1 = nn.Conv3d(dim, dim * expansion, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()
        self.pwconv2 = nn.Conv3d(dim * expansion, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim), requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv2(self.drop(self.act(self.pwconv1(x))))
        x = x * self.gamma.view(1, -1, 1, 1, 1)
        return shortcut + x


class MedNeXtStage(nn.Module):
    def __init__(self, dim: int, depth: int = 2, dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.Sequential(
            *[MedNeXtBlock3D(dim, dropout=dropout) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class Downsample3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            LayerNorm3d(in_ch), nn.Conv3d(in_ch, out_ch, kernel_size=2, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MedNeXtBackbone(nn.Module):
    """
    MedNeXt-style 3D segmentation backbone.

    It uses large-kernel depthwise ConvNeXt blocks and a UNet-like decoder.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        depths: Tuple[int, int, int, int, int] = (2, 2, 2, 2, 2),
        dropout: float = 0.0,
    ):
        super().__init__()
        c = int(base_channels)

        self.stem = nn.Conv3d(in_channels, c, kernel_size=3, padding=1)
        self.enc0 = MedNeXtStage(c, depth=depths[0], dropout=dropout)
        self.down1 = Downsample3D(c, c * 2)
        self.enc1 = MedNeXtStage(c * 2, depth=depths[1], dropout=dropout)
        self.down2 = Downsample3D(c * 2, c * 4)
        self.enc2 = MedNeXtStage(c * 4, depth=depths[2], dropout=dropout)
        self.down3 = Downsample3D(c * 4, c * 8)
        self.enc3 = MedNeXtStage(c * 8, depth=depths[3], dropout=dropout)
        self.down4 = Downsample3D(c * 8, c * 16)
        self.bottleneck = MedNeXtStage(c * 16, depth=depths[4], dropout=dropout)

        self.dec3 = UpBlock3D(c * 16, c * 8, c * 8, dropout=dropout)
        self.dec2 = UpBlock3D(c * 8, c * 4, c * 4, dropout=dropout)
        self.dec1 = UpBlock3D(c * 4, c * 2, c * 2, dropout=dropout)
        self.dec0 = UpBlock3D(c * 2, c, c, dropout=dropout)
        self.seg_head = nn.Conv3d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        input_shape = x.shape[2:]
        e0 = self.enc0(self.stem(x))
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        e3 = self.enc3(self.down3(e2))
        b = self.bottleneck(self.down4(e3))

        d3 = self.dec3(b, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        d0 = self.dec0(d1, e0)
        seg_logits = self.seg_head(d0)
        if seg_logits.shape[2:] != input_shape:
            seg_logits = F.interpolate(
                seg_logits, size=input_shape, mode="trilinear", align_corners=False
            )

        return {
            "seg_logits": seg_logits,
            "bottleneck": b,
            "encoder_features": [e0, e1, e2, e3],
            "decoder_features": [d3, d2, d1, d0],
        }

    def load_pretrained_weights(
        self,
        checkpoint_path: str,
        load_seg_head: bool = True,
        strict: bool = False,
        verbose: bool = True,
    ) -> None:
        _load_pretrained_impl(
            self,
            checkpoint_path,
            load_seg_head=load_seg_head,
            strict=strict,
            verbose=verbose,
        )
