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


class Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class WindowAttention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = max(1, min(num_heads, dim))
        while dim % self.num_heads != 0 and self.num_heads > 1:
            self.num_heads -= 1
        self.head_dim = dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [num_windows * B, window_volume, C]
        b, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


def _pad_to_window(
    x: torch.Tensor, window_size: int
) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    _, _, d, h, w = x.shape
    pd = (window_size - d % window_size) % window_size
    ph = (window_size - h % window_size) % window_size
    pw = (window_size - w % window_size) % window_size
    if pd or ph or pw:
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
    return x, (pd, ph, pw)


def _window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    # x: [B, C, D, H, W]
    b, c, d, h, w = x.shape
    x = x.view(
        b,
        c,
        d // window_size,
        window_size,
        h // window_size,
        window_size,
        w // window_size,
        window_size,
    )
    windows = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
    windows = windows.view(-1, window_size**3, c)
    return windows


def _window_reverse(
    windows: torch.Tensor, window_size: int, b: int, c: int, d: int, h: int, w: int
) -> torch.Tensor:
    x = windows.view(
        b,
        d // window_size,
        h // window_size,
        w // window_size,
        window_size,
        window_size,
        window_size,
        c,
    )
    x = x.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
    return x.view(b, c, d, h, w)


class SwinBlock3D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        window_size: int = 4,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = int(shift_size)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, num_heads=num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio=mlp_ratio, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d0, h0, w0 = x.shape
        shortcut = x
        x, pad = _pad_to_window(x, self.window_size)
        _, _, d, h, w = x.shape

        if self.shift_size > 0 and min(d, h, w) > self.window_size:
            shifted = torch.roll(
                x,
                shifts=(-self.shift_size, -self.shift_size, -self.shift_size),
                dims=(2, 3, 4),
            )
        else:
            shifted = x

        windows = _window_partition(shifted, self.window_size)
        windows = windows + self.attn(self.norm1(windows))
        shifted = _window_reverse(windows, self.window_size, b, c, d, h, w)

        if self.shift_size > 0 and min(d, h, w) > self.window_size:
            x = torch.roll(
                shifted,
                shifts=(self.shift_size, self.shift_size, self.shift_size),
                dims=(2, 3, 4),
            )
        else:
            x = shifted

        pd, ph, pw = pad
        if pd or ph or pw:
            x = x[:, :, :d0, :h0, :w0]

        # channel-last MLP per voxel
        y = x.permute(0, 2, 3, 4, 1).contiguous()
        y = y + self.mlp(self.norm2(y))
        y = y.permute(0, 4, 1, 2, 3).contiguous()
        return shortcut + y


class SwinStage3D(nn.Module):
    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 4,
        window_size: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        blocks = []
        for i in range(depth):
            blocks.append(
                SwinBlock3D(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if i % 2 == 0 else window_size // 2,
                    dropout=dropout,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class SwinUNETRBackbone(nn.Module):
    """
    Lightweight Swin-UNETR-style 3D segmentation backbone.

    This is a self-contained PyTorch implementation for your unified train_seg.py.
    It does not require MONAI, and forward returns {"seg_logits": ...}.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        feature_size: int = 32,
        window_size: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        c = int(feature_size)

        self.enc0 = nn.Sequential(
            ConvNormAct(in_channels, c, 3, 1, dropout=dropout),
            ConvNormAct(c, c, 3, 1, dropout=dropout),
        )
        self.down1 = ConvNormAct(c, c * 2, 3, 2, dropout=dropout)
        self.stage1 = SwinStage3D(
            c * 2, depth=2, num_heads=2, window_size=window_size, dropout=dropout
        )
        self.down2 = ConvNormAct(c * 2, c * 4, 3, 2, dropout=dropout)
        self.stage2 = SwinStage3D(
            c * 4, depth=2, num_heads=4, window_size=window_size, dropout=dropout
        )
        self.down3 = ConvNormAct(c * 4, c * 8, 3, 2, dropout=dropout)
        self.stage3 = SwinStage3D(
            c * 8, depth=2, num_heads=8, window_size=window_size, dropout=dropout
        )
        self.down4 = ConvNormAct(c * 8, c * 16, 3, 2, dropout=dropout)
        self.stage4 = SwinStage3D(
            c * 16, depth=2, num_heads=8, window_size=window_size, dropout=dropout
        )

        self.dec3 = UpBlock3D(c * 16, c * 8, c * 8, dropout=dropout)
        self.dec2 = UpBlock3D(c * 8, c * 4, c * 4, dropout=dropout)
        self.dec1 = UpBlock3D(c * 4, c * 2, c * 2, dropout=dropout)
        self.dec0 = UpBlock3D(c * 2, c, c, dropout=dropout)
        self.seg_head = nn.Conv3d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        input_shape = x.shape[2:]
        e0 = self.enc0(x)
        e1 = self.stage1(self.down1(e0))
        e2 = self.stage2(self.down2(e1))
        e3 = self.stage3(self.down3(e2))
        b = self.stage4(self.down4(e3))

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
