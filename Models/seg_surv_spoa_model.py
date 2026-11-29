"""
Models/seg_surv_spoa_model.py

Segmentation-trained backbone + SPOA + D-ITH + clinical tabular encoder
for BraTS2020 survival prediction.

Expected forward input:
    x:        [B, 4, D, H, W]
    clinical: [B, clinical_dim]; [B, 0] disables the clinical branch entirely

Expected output:
    {
        "seg_logits": [B, num_classes, D, H, W],
        "risk_pred": [B],
        ...
    }

This file does not change the segmentation backbone definition. It wraps the
existing backbone and adds prognosis modules outside the segmentation path.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


Tensor = torch.Tensor


# =========================================================
# 1. Backbone builder
# =========================================================
def build_segmentation_backbone(
    model_name: str,
    in_channels: int = 4,
    num_classes: int = 4,
    base_channels: int = 32,
    dropout: float = 0.0,
    deep_supervision: bool = False,
) -> nn.Module:
    """Build one of the six segmentation backbones used by train_seg.py."""
    name = model_name.lower()

    if name == "nnunet":
        from Models.nnU_Net import NNUNet3DBackbone

        return NNUNet3DBackbone(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            dropout_p=dropout,
            deep_supervision=deep_supervision,
        )

    if name == "segresnet":
        from Models.Segresnet import SegResNetBackbone

        return SegResNetBackbone(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    if name == "transbts":
        from Models.transbts_backbone import TransBTSBackbone

        return TransBTSBackbone(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    if name == "swin_unetr":
        from Models.swin_unetr_backbone import SwinUNETRBackbone

        return SwinUNETRBackbone(
            in_channels=in_channels, num_classes=num_classes, feature_size=base_channels
        )

    if name == "mednext":
        from Models.mednext_backbone import MedNeXtBackbone

        return MedNeXtBackbone(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    if name == "sam_med3d":
        from Models.sam_med3d_backbone import SAMMed3DBackbone

        return SAMMed3DBackbone(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    raise ValueError(f"Unsupported backbone: {model_name}")


# =========================================================
# 2. Checkpoint loading helpers
# =========================================================
def _extract_state_dict(checkpoint: Any) -> Dict[str, Tensor]:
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


def _clean_state_dict_keys(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    cleaned = OrderedDict()
    prefixes = ["module.", "model.", "network.", "net.", "backbone."]
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


def _is_seg_head_key(key: str) -> bool:
    lower = key.lower()
    return (
        "seg_head" in lower
        or "seg_heads" in lower
        or "seg_outputs" in lower
        or "final" in lower
        or "classifier" in lower
    )


def load_weights_into_module(
    module: nn.Module,
    checkpoint_path: str,
    load_seg_head: bool = True,
    strict: bool = False,
    verbose: bool = True,
) -> Dict[str, int]:
    """Load checkpoint into a module with safe shape matching."""
    if checkpoint_path is None or checkpoint_path == "":
        return {"loaded": 0, "skipped": 0, "missing": 0, "unexpected": 0}

    checkpoint_path = str(checkpoint_path)
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if hasattr(module, "load_pretrained_weights"):
        try:
            module.load_pretrained_weights(
                checkpoint_path=checkpoint_path,
                load_seg_head=load_seg_head,
                strict=strict,
                verbose=verbose,
            )
            return {"loaded": -1, "skipped": -1, "missing": -1, "unexpected": -1}
        except TypeError:
            module.load_pretrained_weights(
                checkpoint_path=checkpoint_path,
                load_seg_head=load_seg_head,
                verbose=verbose,
            )
            return {"loaded": -1, "skipped": -1, "missing": -1, "unexpected": -1}

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = _clean_state_dict_keys(_extract_state_dict(checkpoint))
    own_state = module.state_dict()

    matched = OrderedDict()
    skipped = 0
    for k, v in state_dict.items():
        if not load_seg_head and _is_seg_head_key(k):
            skipped += 1
            continue
        if k in own_state and tuple(own_state[k].shape) == tuple(v.shape):
            matched[k] = v
        else:
            skipped += 1

    missing, unexpected = module.load_state_dict(matched, strict=False)
    if strict and (len(missing) > 0 or len(unexpected) > 0):
        raise RuntimeError(
            f"Strict loading failed: missing={len(missing)}, unexpected={len(unexpected)}"
        )

    if verbose:
        print(
            f"[load_weights_into_module] {checkpoint_path} | "
            f"loaded={len(matched)} | skipped={skipped} | "
            f"missing={len(missing)} | unexpected={len(unexpected)}"
        )

    return {
        "loaded": len(matched),
        "skipped": skipped,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }


# =========================================================
# 3. SPOA feature adapter
# =========================================================
class SPOAFeatureAdapter(nn.Module):
    """
    Segmentation-Preserving Orthogonal Adaptation at feature level.

    It learns a residual feature r = A(f), then removes the component of r that
    is parallel to the original segmentation-trained feature f:
        r_perp = r - <r, f>/<f, f> * f
        f_spoa = f + alpha * r_perp

    The segmentation logits are produced by the original backbone. This adapter
    only provides prognosis features, so the segmentation path is preserved by
    construction. If the backbone is also unfrozen, train.py can optionally add
    gradient projection with --spoa-grad-proj.
    """

    def __init__(
        self,
        feature_channels: int,
        token_dim: int = 128,
        hidden_channels: Optional[int] = None,
        dropout: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        hidden_channels = hidden_channels or feature_channels
        self.eps = float(eps)
        self.alpha = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

        self.adapter = nn.Sequential(
            nn.Conv3d(feature_channels, hidden_channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout3d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv3d(hidden_channels, feature_channels, kernel_size=1, bias=False),
        )
        self.token_proj = nn.Sequential(
            nn.Linear(feature_channels, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, feature: Tensor) -> Tuple[Tensor, Tensor]:
        residual = self.adapter(feature)

        # Orthogonal projection per sample in the flattened feature space.
        f_flat = feature.flatten(1)
        r_flat = residual.flatten(1)
        dot = torch.sum(r_flat * f_flat, dim=1, keepdim=True)
        denom = torch.sum(f_flat * f_flat, dim=1, keepdim=True).clamp_min(self.eps)
        r_perp = r_flat - dot / denom * f_flat
        r_perp = r_perp.view_as(feature)

        adapted_feature = feature + self.alpha * r_perp
        pooled = F.adaptive_avg_pool3d(adapted_feature, output_size=1).flatten(1)
        token = self.token_proj(pooled)
        return token, adapted_feature


# =========================================================
# 4. Differentiable ITH encoder
# =========================================================
class DifferentiableITHEncoder(nn.Module):
    """
    D-ITH token encoder.

    It uses soft BraTS region masks from seg_logits and computes differentiable
    region-level statistics and soft prototype-assignment histograms.

    Regions:
        WT = NCR/NET + ED + ET
        TC = NCR/NET + ET
        ET = ET
        NCR/NET = class 1
        ED = class 2
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        token_dim: int = 128,
        num_prototypes: int = 4,
        grid_size: int = 16,
        temperature: float = 0.5,
        dropout: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.num_prototypes = int(num_prototypes)
        self.grid_size = int(grid_size)
        self.temperature = float(temperature)
        self.eps = float(eps)

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, in_channels) * 0.02)

        if self.num_classes == 4:
            self.num_regions = 5
        elif self.num_classes == 3:
            self.num_regions = 3
        else:
            raise ValueError(
                f"DifferentiableITHEncoder only supports "
                f"num_classes=3 (ZZU) or 4 (BraTS), "
                f"got {self.num_classes}"
            )

        feature_dim = self.num_regions * (2 * in_channels + 1) + num_prototypes
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, token_dim),
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    @staticmethod
    def _one_hot_seg(seg: Tensor, num_classes: int) -> Tensor:
        seg = seg.long()
        if num_classes == 4:
            seg = torch.where(seg == 4, torch.full_like(seg, 3), seg)
        seg = seg.clamp(min=0, max=num_classes - 1)
        one_hot = F.one_hot(seg, num_classes=num_classes).permute(0, 4, 1, 2, 3).float()
        return one_hot

    def _soft_regions(self, probs: Tensor) -> List[Tensor]:
        """
        Construct dataset-specific soft tumor regions.

        BraTS:
            0 = background
            1 = NCR/NET
            2 = ED
            3 = ET

            WT = NCR/NET + ED + ET
            TC = NCR/NET + ET

            regions:
                WT
                TC
                ET
                NCR/NET
                ED

        ZZU:
            0 = background
            1 = WT excluding TC
            2 = TC

            WT = WT_without_TC + TC

            regions:
                WT
                TC
                WT_without_TC
        """

        if probs.ndim != 5:
            raise ValueError(
                f"Expected probs shape [B,C,D,H,W], " f"got {tuple(probs.shape)}"
            )

        if probs.shape[1] != self.num_classes:
            raise ValueError(
                f"D-ITH probability channel mismatch: "
                f"probs has {probs.shape[1]} channels, "
                f"but num_classes={self.num_classes}"
            )

        if self.num_classes == 4:
            p_ncr = probs[:, 1:2]
            p_ed = probs[:, 2:3]
            p_et = probs[:, 3:4]

            p_wt = p_ncr + p_ed + p_et
            p_tc = p_ncr + p_et

            return [p_wt, p_tc, p_et, p_ncr, p_ed]

        if self.num_classes == 3:
            p_wt_without_tc = probs[:, 1:2]
            p_tc = probs[:, 2:3]

            p_wt = p_wt_without_tc + p_tc

            return [p_wt, p_tc, p_wt_without_tc]

        raise ValueError(f"Unsupported num_classes for D-ITH: " f"{self.num_classes}")

    def forward(
        self,
        image: Tensor,
        seg_logits: Tensor,
        seg_target: Optional[Tensor] = None,
        use_gt_mask: bool = False,
    ) -> Tensor:
        if seg_logits.shape[2:] != image.shape[2:]:
            seg_logits = F.interpolate(
                seg_logits, size=image.shape[2:], mode="trilinear", align_corners=False
            )

        if use_gt_mask and seg_target is not None:
            probs = self._one_hot_seg(seg_target, self.num_classes).to(
                device=image.device, dtype=image.dtype
            )
        else:
            probs = torch.softmax(seg_logits, dim=1)

        target_size = (self.grid_size, self.grid_size, self.grid_size)
        image_small = F.adaptive_avg_pool3d(image, output_size=target_size)
        probs_small = F.adaptive_avg_pool3d(probs, output_size=target_size)

        regions = self._soft_regions(probs_small)
        stat_features: List[Tensor] = []

        for mask in regions:
            denom = mask.sum(dim=(2, 3, 4)).clamp_min(self.eps)  # [B, 1]
            mean = (image_small * mask).sum(dim=(2, 3, 4)) / denom  # [B, C]
            var = ((image_small - mean[:, :, None, None, None]) ** 2 * mask).sum(
                dim=(2, 3, 4)
            ) / denom
            std = torch.sqrt(var.clamp_min(0.0) + self.eps)
            size = mask.mean(dim=(2, 3, 4))
            stat_features.extend([mean, std, size])

        # Soft prototype assignment over tumor area, using modality vector at each voxel.
        b, c, d, h, w = image_small.shape
        voxels = image_small.flatten(2).transpose(1, 2)  # [B, N, C]
        proto = self.prototypes[None, :, :]  # [1, K, C]
        dist = torch.cdist(voxels, proto.expand(b, -1, -1), p=2) ** 2  # [B, N, K]
        assign = torch.softmax(-dist / max(self.temperature, self.eps), dim=-1)

        tumor_mask = regions[0].flatten(2).transpose(1, 2)  # [B, N, 1], WT
        proto_hist = (assign * tumor_mask).sum(dim=1) / tumor_mask.sum(dim=1).clamp_min(
            self.eps
        )

        feature = torch.cat(stat_features + [proto_hist], dim=1)
        token = self.mlp(feature)
        return token


# =========================================================
# 5. Clinical table encoder
# =========================================================
class ClinicalTabularEncoder(nn.Module):
    """Encode tabular variables, e.g. [age_z, EOR_GTR, EOR_STR, EOR_unknown]."""

    def __init__(
        self,
        clinical_dim: int = 4,
        token_dim: int = 128,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, token_dim),
            nn.LayerNorm(token_dim),
        )

    def forward(self, clinical: Tensor) -> Tensor:
        return self.net(clinical.float())


# =========================================================
# 6. Global consensus attention
# =========================================================
class GlobalConsensusAttention(nn.Module):
    """
    GCA/CMGF-style token fusion.

    First sum all tokens as a global consensus token. Then each token is used as
    query, and the consensus token is used as key/value.
    """

    def __init__(
        self,
        token_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        depth: int = 1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(int(depth)):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm_q": nn.LayerNorm(token_dim),
                        "norm_c": nn.LayerNorm(token_dim),
                        "attn": nn.MultiheadAttention(
                            token_dim, num_heads, dropout=dropout, batch_first=True
                        ),
                        "ffn": nn.Sequential(
                            nn.LayerNorm(token_dim),
                            nn.Linear(token_dim, token_dim * 4),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(token_dim * 4, token_dim),
                            nn.Dropout(dropout),
                        ),
                    }
                )
            )

    def forward(self, tokens: Tensor) -> Tensor:
        # tokens: [B, N, T]
        x = tokens
        for layer in self.layers:
            consensus = x.sum(dim=1, keepdim=True)  # [B, 1, T]
            q = layer["norm_q"](x)
            kv = layer["norm_c"](consensus)
            attn_out, _ = layer["attn"](q, kv, kv, need_weights=False)
            x = x + attn_out
            x = x + layer["ffn"](x)
        return x


# =========================================================
# 7. Overall segmentation-survival model
# =========================================================
class SegSurvSPOAModel(nn.Module):
    def __init__(
        self,
        backbone_name: str = "nnunet",
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        token_dim: int = 128,
        clinical_dim: int = 4,
        dropout: float = 0.1,
        deep_supervision: bool = False,
        freeze_backbone: bool = False,
        detach_backbone_features: bool = False,
        detach_seg_for_dith: bool = True,
        use_gt_dith_mask: bool = False,
        dith_num_prototypes: int = 4,
        dith_grid_size: int = 16,
        gca_heads: int = 4,
        gca_depth: int = 1,
        pretrained_backbone: str = "",
        load_seg_head: bool = True,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)
        self.token_dim = int(token_dim)
        self.clinical_dim = int(clinical_dim)
        if self.clinical_dim < 0 or self.clinical_dim != clinical_dim:
            raise ValueError(
                "clinical_dim must be a nonnegative integer; use 0 for no clinical input"
            )
        self.freeze_backbone_flag = bool(freeze_backbone)
        self.detach_backbone_features = bool(detach_backbone_features)
        self.detach_seg_for_dith = bool(detach_seg_for_dith)
        self.use_gt_dith_mask = bool(use_gt_dith_mask)

        self.backbone = build_segmentation_backbone(
            model_name=backbone_name,
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            dropout=dropout,
            deep_supervision=deep_supervision,
        )

        if pretrained_backbone:
            self.load_segmentation_weights(
                pretrained_backbone, load_seg_head=load_seg_head, verbose=True
            )

        # We use the final decoder feature as prognosis image feature. In all
        # provided backbones this channel count is base_channels.
        self.spoa = SPOAFeatureAdapter(
            feature_channels=base_channels, token_dim=token_dim, dropout=dropout
        )
        self.dith = DifferentiableITHEncoder(
            in_channels=in_channels,
            num_classes=num_classes,
            token_dim=token_dim,
            num_prototypes=dith_num_prototypes,
            grid_size=dith_grid_size,
            dropout=dropout,
        )
        # A zero-width Linear still produces a learned bias. For an imaging-only
        # ablation, omit the encoder and its token instead of passing zeros.
        self.clinical_encoder = (
            ClinicalTabularEncoder(
                clinical_dim=self.clinical_dim, token_dim=token_dim, dropout=dropout
            )
            if self.clinical_dim > 0
            else None
        )
        self.fusion = GlobalConsensusAttention(
            token_dim=token_dim, num_heads=gca_heads, dropout=dropout, depth=gca_depth
        )
        self.risk_head = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, 1),
        )

        if self.freeze_backbone_flag:
            self.freeze_backbone()

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.freeze_backbone_flag = True

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True
        self.freeze_backbone_flag = False

    def backbone_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def load_segmentation_weights(
        self, checkpoint_path: str, load_seg_head: bool = True, verbose: bool = True
    ) -> Dict[str, int]:
        return load_weights_into_module(
            module=self.backbone,
            checkpoint_path=checkpoint_path,
            load_seg_head=load_seg_head,
            strict=False,
            verbose=verbose,
        )

    @staticmethod
    def _get_seg_logits(backbone_outputs: Any) -> Tensor:
        if isinstance(backbone_outputs, dict):
            if "seg_logits" not in backbone_outputs:
                raise KeyError("backbone output dict must contain 'seg_logits'")
            return backbone_outputs["seg_logits"]
        if torch.is_tensor(backbone_outputs):
            return backbone_outputs
        raise TypeError(f"Unsupported backbone output type: {type(backbone_outputs)}")

    @staticmethod
    def _select_decoder_feature(backbone_outputs: Any, seg_logits: Tensor) -> Tensor:
        if isinstance(backbone_outputs, dict):
            if "decoder_feature" in backbone_outputs:
                return backbone_outputs["decoder_feature"]
            if (
                "decoder_features" in backbone_outputs
                and len(backbone_outputs["decoder_features"]) > 0
            ):
                return backbone_outputs["decoder_features"][-1]
        # Fallback: use segmentation probabilities. This is less ideal but keeps
        # the wrapper robust if a new backbone only returns seg_logits.
        return torch.softmax(seg_logits, dim=1)

    def forward(
        self, x: Tensor, clinical: Tensor, seg_target: Optional[Tensor] = None
    ) -> Dict[str, Any]:
        if not torch.is_tensor(clinical):
            raise TypeError(
                f"clinical must be a Tensor with shape [B, {self.clinical_dim}]; "
                "use an empty [B, 0] tensor when clinical_dim=0"
            )
        expected_shape = (x.shape[0], self.clinical_dim)
        if tuple(clinical.shape) != expected_shape:
            raise ValueError(
                f"clinical must have shape {expected_shape} to match the image "
                f"batch and clinical_dim={self.clinical_dim}; got {tuple(clinical.shape)}"
            )
        backbone_outputs = self.backbone(x)
        seg_logits = self._get_seg_logits(backbone_outputs)
        image_feature = self._select_decoder_feature(backbone_outputs, seg_logits)

        # If fallback feature is seg prob, channel count may not be base_channels.
        if image_feature.shape[1] != self.base_channels:
            # Project to base_channels lazily is unsafe; fail loudly so the
            # corresponding backbone can expose decoder_features.
            raise ValueError(
                f"Selected feature has {image_feature.shape[1]} channels, but SPOA expects "
                f"base_channels={self.base_channels}. Please make the backbone return "
                "decoder_features[-1] with base_channels channels."
            )

        if self.detach_backbone_features:
            image_feature = image_feature.detach()

        spoa_token, spoa_feature = self.spoa(image_feature)

        dith_seg_logits = (
            seg_logits.detach() if self.detach_seg_for_dith else seg_logits
        )
        dith_token = self.dith(
            image=x,
            seg_logits=dith_seg_logits,
            seg_target=seg_target,
            use_gt_mask=self.use_gt_dith_mask,
        )
        token_list = [spoa_token, dith_token]
        clinical_token = None
        if self.clinical_encoder is not None:
            clinical_token = self.clinical_encoder(clinical)
            token_list.append(clinical_token)

        tokens = torch.stack(token_list, dim=1)  # [B, 2 or 3, T]
        fused_tokens = self.fusion(tokens)
        fused = fused_tokens.mean(dim=1)
        risk_pred = self.risk_head(fused).view(-1)

        out: Dict[str, Any] = {
            "seg_logits": seg_logits,
            "risk_pred": risk_pred,
            "tokens": fused_tokens,
            "spoa_token": spoa_token,
            "dith_token": dith_token,
            "clinical_token": clinical_token,
            "spoa_feature": spoa_feature,
        }
        if isinstance(backbone_outputs, dict):
            out["backbone_outputs"] = backbone_outputs
        return out
