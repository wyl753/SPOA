from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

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


class SAMTransformerBlock3D(nn.Module):
    """A compact ViT block used at low resolution, SAM-Med3D-style."""

    def __init__(
        self, dim: int, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.0
    ):
        super().__init__()
        num_heads = min(num_heads, dim)
        while dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        attn_out, _ = self.attn(y, y, y, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SAMMed3DBackbone(nn.Module):
    """
    SAM-Med3D-style segmentation backbone for your current train_seg.py.

    This file is self-contained. It is not the official SAM-Med3D repository,
    but it follows the same practical structure needed here:
        image adapter -> 3D encoder -> low-resolution ViT -> decoder -> seg_logits.
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        transformer_depth: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        c = int(base_channels)
        token_dim = c * 8

        # Input adapter: maps BraTS 4 MRI modalities to encoder channels.
        self.input_adapter = nn.Sequential(
            ConvNormAct(in_channels, c, 3, 1, dropout=dropout),
            ConvNormAct(c, c, 3, 1, dropout=dropout),
        )
        self.enc1 = nn.Sequential(
            ResidualBlock3D(c, c * 2, stride=2, dropout=dropout),
            ResidualBlock3D(c * 2, c * 2, stride=1, dropout=dropout),
        )
        self.enc2 = nn.Sequential(
            ResidualBlock3D(c * 2, c * 4, stride=2, dropout=dropout),
            ResidualBlock3D(c * 4, c * 4, stride=1, dropout=dropout),
        )
        self.enc3 = nn.Sequential(
            ResidualBlock3D(c * 4, token_dim, stride=2, dropout=dropout),
            ResidualBlock3D(token_dim, token_dim, stride=1, dropout=dropout),
        )

        self.neck = nn.Sequential(
            nn.Conv3d(token_dim, token_dim, kernel_size=1, bias=False),
            _group_norm(token_dim),
            nn.GELU(),
        )
        self.image_encoder = nn.ModuleList(
            [
                SAMTransformerBlock3D(token_dim, num_heads=num_heads, dropout=dropout)
                for _ in range(transformer_depth)
            ]
        )
        self.prompt_free_adapter = nn.Sequential(
            nn.Conv3d(
                token_dim,
                token_dim,
                kernel_size=3,
                padding=1,
                groups=token_dim,
                bias=False,
            ),
            nn.Conv3d(token_dim, token_dim, kernel_size=1, bias=False),
            _group_norm(token_dim),
            nn.GELU(),
        )

        self.dec2 = UpBlock3D(token_dim, c * 4, c * 4, dropout=dropout)
        self.dec1 = UpBlock3D(c * 4, c * 2, c * 2, dropout=dropout)
        self.dec0 = UpBlock3D(c * 2, c, c, dropout=dropout)
        self.seg_head = nn.Conv3d(c, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, Any]:
        input_shape = x.shape[2:]
        e0 = self.input_adapter(x)
        e1 = self.enc1(e0)
        e2 = self.enc2(e1)
        b = self.neck(self.enc3(e2))

        b_shape = b.shape
        tokens = b.flatten(2).transpose(1, 2)  # [B, N, C]
        for block in self.image_encoder:
            tokens = block(tokens)
        b = tokens.transpose(1, 2).reshape(b_shape)
        b = b + self.prompt_free_adapter(b)

        d2 = self.dec2(b, e2)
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
            "encoder_features": [e0, e1, e2],
            "decoder_features": [d2, d1, d0],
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

    @staticmethod
    def freeze_sammed3d_encoder_train_adapter_decoder(model: nn.Module) -> nn.Module:
        """
        Compatibility helper with earlier SAM-Med3D experiments.
        Freezes the ViT image_encoder, keeps input_adapter, decoder and seg_head trainable.
        """
        for name, p in model.named_parameters():
            if name.startswith("image_encoder"):
                p.requires_grad = False
            else:
                p.requires_grad = True
        return model

    @staticmethod
    def unfreeze_all_parameters(model: nn.Module) -> nn.Module:
        for p in model.parameters():
            p.requires_grad = True
        return model

    @staticmethod
    def load_sammed3d_pretrained_weights(
        model: nn.Module,
        checkpoint_path: str,
        load_image_encoder: bool = True,
        load_input_adapter: bool = True,
        load_decoder: bool = True,
        verbose: bool = True,
    ) -> nn.Module:
        """
        Compatibility wrapper for older code.
        It filters major modules by name before loading.
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = _strip_common_prefixes(_extract_state_dict(checkpoint))
        filtered = {}
        for k, v in state_dict.items():
            lk = k.lower()
            if not load_image_encoder and ("image_encoder" in lk or "neck" in lk):
                continue
            if not load_input_adapter and "input_adapter" in lk:
                continue
            if not load_decoder and ("dec" in lk or "seg_head" in lk):
                continue
            filtered[k] = v
        filtered = _filter_state_dict_for_model(
            model, filtered, load_seg_head=load_decoder
        )
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        if verbose:
            print(f"Loaded SAM-Med3D-style pretrained weights: {checkpoint_path}")
            print(f"  loaded keys: {len(filtered)}")
            print(f"  missing keys: {len(missing)}")
            print(f"  unexpected keys: {len(unexpected)}")
        return model
