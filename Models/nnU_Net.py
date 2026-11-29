"""
Models/nnU_Net.py

Official nnU-Net v1 Generic_UNet-style 3D network adapted to the current
train_seg.py interface.

Important:
- nnU-Net is a self-configuring framework. In the official repository, the
  exact network topology is generated from dataset-specific plans.
- This file implements the official v1 Generic_UNet architecture pattern
  used by nnU-Net: StackedConvLayers, ConvDropoutNormNonlin, convolutional
  pooling, convolutional upsampling, deep supervision heads, InstanceNorm3d,
  LeakyReLU and He initialization.
- The only project-specific adaptation is the outer class name and the
  forward output dict: outputs["seg_logits"] is used by your train_seg.py.

Expected input:
    x: [B, 4, D, H, W]

Expected output:
    {
        "seg_logits": [B, num_classes, D, H, W],
        "deep_supervision_logits": optional list[Tensor],
        "encoder_features": list[Tensor],
        "decoder_features": list[Tensor],
        "bottleneck": Tensor,
        "decoder_feature": Tensor,
    }

BraTS2020 setting after dataloader remapping:
    0 = background
    1 = NCR/NET
    2 = ED
    3 = ET
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor
MaybeTuple = Union[int, Tuple[int, int, int]]


class InitWeights_He:
    """nnU-Net v1-style He initialization for Conv/ConvTranspose layers."""

    def __init__(self, neg_slope: float = 1e-2) -> None:
        self.neg_slope = neg_slope

    def __call__(self, module: nn.Module) -> None:
        if isinstance(
            module, (nn.Conv3d, nn.ConvTranspose3d, nn.Conv2d, nn.ConvTranspose2d)
        ):
            nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)


class ConvDropoutNormNonlin(nn.Module):
    """
    Official nnU-Net v1 block pattern:
        Conv -> Dropout(optional) -> Norm -> LeakyReLU
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        conv_op: type[nn.Module] = nn.Conv3d,
        conv_kwargs: Optional[Dict[str, Any]] = None,
        norm_op: Optional[type[nn.Module]] = nn.InstanceNorm3d,
        norm_op_kwargs: Optional[Dict[str, Any]] = None,
        dropout_op: Optional[type[nn.Module]] = nn.Dropout3d,
        dropout_op_kwargs: Optional[Dict[str, Any]] = None,
        nonlin: type[nn.Module] = nn.LeakyReLU,
        nonlin_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if conv_kwargs is None:
            conv_kwargs = {
                "kernel_size": 3,
                "stride": 1,
                "padding": 1,
                "dilation": 1,
                "bias": True,
            }
        if norm_op_kwargs is None:
            norm_op_kwargs = {"eps": 1e-5, "affine": True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {"p": 0.0, "inplace": True}
        if nonlin_kwargs is None:
            nonlin_kwargs = {"negative_slope": 1e-2, "inplace": True}

        self.conv = conv_op(input_channels, output_channels, **conv_kwargs)
        self.dropout = None
        if dropout_op is not None and float(dropout_op_kwargs.get("p", 0.0)) > 0:
            self.dropout = dropout_op(**dropout_op_kwargs)
        self.instnorm = (
            norm_op(output_channels, **norm_op_kwargs) if norm_op is not None else None
        )
        self.lrelu = nonlin(**nonlin_kwargs)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv(x)
        if self.dropout is not None:
            x = self.dropout(x)
        if self.instnorm is not None:
            x = self.instnorm(x)
        x = self.lrelu(x)
        return x


class StackedConvLayers(nn.Module):
    """
    Official nnU-Net v1-style repeated ConvDropoutNormNonlin layers.
    The initial stride is applied only to the first conv in the stack.
    """

    def __init__(
        self,
        input_feature_channels: int,
        output_feature_channels: int,
        num_convs: int,
        conv_op: type[nn.Module] = nn.Conv3d,
        conv_kwargs: Optional[Dict[str, Any]] = None,
        norm_op: Optional[type[nn.Module]] = nn.InstanceNorm3d,
        norm_op_kwargs: Optional[Dict[str, Any]] = None,
        dropout_op: Optional[type[nn.Module]] = nn.Dropout3d,
        dropout_op_kwargs: Optional[Dict[str, Any]] = None,
        nonlin: type[nn.Module] = nn.LeakyReLU,
        nonlin_kwargs: Optional[Dict[str, Any]] = None,
        first_stride: Optional[Tuple[int, int, int]] = None,
        basic_block: type[nn.Module] = ConvDropoutNormNonlin,
    ) -> None:
        super().__init__()
        if conv_kwargs is None:
            conv_kwargs = {
                "kernel_size": 3,
                "stride": 1,
                "padding": 1,
                "dilation": 1,
                "bias": True,
            }

        self.input_channels = int(input_feature_channels)
        self.output_channels = int(output_feature_channels)

        blocks: List[nn.Module] = []
        for i in range(num_convs):
            this_conv_kwargs = dict(conv_kwargs)
            if i == 0 and first_stride is not None:
                this_conv_kwargs["stride"] = first_stride
            else:
                this_conv_kwargs["stride"] = conv_kwargs.get("stride", 1)

            blocks.append(
                basic_block(
                    input_channels=input_feature_channels
                    if i == 0
                    else output_feature_channels,
                    output_channels=output_feature_channels,
                    conv_op=conv_op,
                    conv_kwargs=this_conv_kwargs,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    dropout_op=dropout_op,
                    dropout_op_kwargs=dropout_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                )
            )
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x: Tensor) -> Tensor:
        return self.blocks(x)


def _to_3tuple(x: MaybeTuple) -> Tuple[int, int, int]:
    if isinstance(x, int):
        return (x, x, x)
    if len(x) != 3:
        raise ValueError(f"Expected int or length-3 tuple, got {x}")
    return tuple(int(v) for v in x)


def _default_kernel_sizes(num_pool: int) -> List[Tuple[int, int, int]]:
    return [(3, 3, 3) for _ in range(num_pool + 1)]


def _default_pool_kernel_sizes(num_pool: int) -> List[Tuple[int, int, int]]:
    return [(2, 2, 2) for _ in range(num_pool)]


class Generic_UNet(nn.Module):
    """
    nnU-Net v1 Generic_UNet-style architecture.

    This class intentionally follows the official naming and construction pattern:
        conv_blocks_context, tu, conv_blocks_localization, seg_outputs
    """

    def __init__(
        self,
        input_channels: int,
        base_num_features: int,
        num_classes: int,
        num_pool: int,
        num_conv_per_stage: int = 2,
        feat_map_mul_on_downscale: int = 2,
        conv_op: type[nn.Module] = nn.Conv3d,
        norm_op: Optional[type[nn.Module]] = nn.InstanceNorm3d,
        norm_op_kwargs: Optional[Dict[str, Any]] = None,
        dropout_op: Optional[type[nn.Module]] = nn.Dropout3d,
        dropout_op_kwargs: Optional[Dict[str, Any]] = None,
        nonlin: type[nn.Module] = nn.LeakyReLU,
        nonlin_kwargs: Optional[Dict[str, Any]] = None,
        deep_supervision: bool = False,
        dropout_in_localization: bool = False,
        weight_initializer: Optional[Any] = None,
        pool_op_kernel_sizes: Optional[Sequence[MaybeTuple]] = None,
        conv_kernel_sizes: Optional[Sequence[MaybeTuple]] = None,
        upscale_logits: bool = False,
        convolutional_pooling: bool = True,
        convolutional_upsampling: bool = True,
        max_num_features: int = 320,
    ) -> None:
        super().__init__()

        if conv_op is not nn.Conv3d:
            raise ValueError(
                "This project wrapper is for 3D BraTS training and expects nn.Conv3d."
            )
        if norm_op_kwargs is None:
            norm_op_kwargs = {"eps": 1e-5, "affine": True}
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {"p": 0.0, "inplace": True}
        if nonlin_kwargs is None:
            nonlin_kwargs = {"negative_slope": 1e-2, "inplace": True}
        if pool_op_kernel_sizes is None:
            pool_op_kernel_sizes = _default_pool_kernel_sizes(num_pool)
        if conv_kernel_sizes is None:
            conv_kernel_sizes = _default_kernel_sizes(num_pool)

        self.input_channels = int(input_channels)
        self.base_num_features = int(base_num_features)
        self.num_classes = int(num_classes)
        self.num_pool = int(num_pool)
        self.deep_supervision = bool(deep_supervision)
        self.do_ds = bool(deep_supervision)
        self.upscale_logits = bool(upscale_logits)
        self.convolutional_pooling = bool(convolutional_pooling)
        self.convolutional_upsampling = bool(convolutional_upsampling)
        self.max_num_features = int(max_num_features)

        self.pool_op_kernel_sizes = [_to_3tuple(k) for k in pool_op_kernel_sizes]
        self.conv_kernel_sizes = [_to_3tuple(k) for k in conv_kernel_sizes]
        if len(self.pool_op_kernel_sizes) != self.num_pool:
            raise ValueError("len(pool_op_kernel_sizes) must equal num_pool")
        if len(self.conv_kernel_sizes) != self.num_pool + 1:
            raise ValueError("len(conv_kernel_sizes) must equal num_pool + 1")

        self.conv_op = conv_op
        self.norm_op = norm_op
        self.norm_op_kwargs = norm_op_kwargs
        self.dropout_op = dropout_op
        self.dropout_op_kwargs = dropout_op_kwargs
        self.nonlin = nonlin
        self.nonlin_kwargs = nonlin_kwargs

        self.conv_blocks_context = nn.ModuleList()
        self.conv_blocks_localization = nn.ModuleList()
        self.td = nn.ModuleList()
        self.tu = nn.ModuleList()
        self.seg_outputs = nn.ModuleList()

        output_features = int(base_num_features)
        input_features = int(input_channels)

        # Context pathway. Downsampling is performed via stride in the first conv
        # of each stage when convolutional_pooling=True.
        for d in range(self.num_pool):
            current_kernel = self.conv_kernel_sizes[d]
            conv_kwargs = {
                "kernel_size": current_kernel,
                "stride": 1,
                "padding": tuple(k // 2 for k in current_kernel),
                "dilation": 1,
                "bias": True,
            }

            first_stride = (
                self.pool_op_kernel_sizes[d - 1]
                if (d > 0 and self.convolutional_pooling)
                else None
            )

            self.conv_blocks_context.append(
                StackedConvLayers(
                    input_feature_channels=input_features,
                    output_feature_channels=output_features,
                    num_convs=num_conv_per_stage,
                    conv_op=conv_op,
                    conv_kwargs=conv_kwargs,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    dropout_op=dropout_op,
                    dropout_op_kwargs=dropout_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                    first_stride=first_stride,
                )
            )

            if not self.convolutional_pooling:
                self.td.append(nn.MaxPool3d(self.pool_op_kernel_sizes[d]))

            input_features = output_features
            output_features = int(np.round(output_features * feat_map_mul_on_downscale))
            output_features = min(output_features, self.max_num_features)

        # Bottleneck.
        current_kernel = self.conv_kernel_sizes[self.num_pool]
        conv_kwargs = {
            "kernel_size": current_kernel,
            "stride": 1,
            "padding": tuple(k // 2 for k in current_kernel),
            "dilation": 1,
            "bias": True,
        }
        first_stride = (
            self.pool_op_kernel_sizes[-1] if self.convolutional_pooling else None
        )

        # If transposed convs are used, keep bottleneck output_features as its output.
        # If interpolation upsampling is used, output features must match skip channels.
        final_num_features = (
            output_features
            if self.convolutional_upsampling
            else self.conv_blocks_context[-1].output_channels
        )

        self.conv_blocks_context.append(
            nn.Sequential(
                StackedConvLayers(
                    input_feature_channels=input_features,
                    output_feature_channels=output_features,
                    num_convs=max(1, num_conv_per_stage - 1),
                    conv_op=conv_op,
                    conv_kwargs=conv_kwargs,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    dropout_op=dropout_op,
                    dropout_op_kwargs=dropout_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                    first_stride=first_stride,
                ),
                StackedConvLayers(
                    input_feature_channels=output_features,
                    output_feature_channels=final_num_features,
                    num_convs=1,
                    conv_op=conv_op,
                    conv_kwargs=conv_kwargs,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    dropout_op=dropout_op,
                    dropout_op_kwargs=dropout_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                    first_stride=None,
                ),
            )
        )

        # Localization pathway.
        for u in range(self.num_pool):
            nfeatures_from_down = final_num_features
            nfeatures_from_skip = self.conv_blocks_context[-(2 + u)].output_channels
            n_features_after_tu_and_concat = nfeatures_from_skip * 2

            if u != self.num_pool - 1 and not self.convolutional_upsampling:
                final_num_features = self.conv_blocks_context[-(3 + u)].output_channels
            else:
                final_num_features = nfeatures_from_skip

            pool_kernel = self.pool_op_kernel_sizes[-(u + 1)]
            if self.convolutional_upsampling:
                self.tu.append(
                    nn.ConvTranspose3d(
                        nfeatures_from_down,
                        nfeatures_from_skip,
                        kernel_size=pool_kernel,
                        stride=pool_kernel,
                        bias=False,
                    )
                )
            else:
                self.tu.append(
                    nn.Upsample(
                        scale_factor=pool_kernel, mode="trilinear", align_corners=False
                    )
                )

            loc_dropout_kwargs = dict(dropout_op_kwargs)
            if not dropout_in_localization:
                loc_dropout_kwargs["p"] = 0.0

            loc_kernel = self.conv_kernel_sizes[-(u + 2)]
            loc_conv_kwargs = {
                "kernel_size": loc_kernel,
                "stride": 1,
                "padding": tuple(k // 2 for k in loc_kernel),
                "dilation": 1,
                "bias": True,
            }

            self.conv_blocks_localization.append(
                nn.Sequential(
                    StackedConvLayers(
                        input_feature_channels=n_features_after_tu_and_concat,
                        output_feature_channels=nfeatures_from_skip,
                        num_convs=max(1, num_conv_per_stage - 1),
                        conv_op=conv_op,
                        conv_kwargs=loc_conv_kwargs,
                        norm_op=norm_op,
                        norm_op_kwargs=norm_op_kwargs,
                        dropout_op=dropout_op,
                        dropout_op_kwargs=loc_dropout_kwargs,
                        nonlin=nonlin,
                        nonlin_kwargs=nonlin_kwargs,
                        first_stride=None,
                    ),
                    StackedConvLayers(
                        input_feature_channels=nfeatures_from_skip,
                        output_feature_channels=final_num_features,
                        num_convs=1,
                        conv_op=conv_op,
                        conv_kwargs=loc_conv_kwargs,
                        norm_op=norm_op,
                        norm_op_kwargs=norm_op_kwargs,
                        dropout_op=dropout_op,
                        dropout_op_kwargs=loc_dropout_kwargs,
                        nonlin=nonlin,
                        nonlin_kwargs=nonlin_kwargs,
                        first_stride=None,
                    ),
                )
            )
            self.seg_outputs.append(
                conv_op(
                    final_num_features,
                    num_classes,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=True,
                )
            )

        if weight_initializer is None:
            weight_initializer = InitWeights_He(1e-2)
        self.apply(weight_initializer)

    def forward(self, x: Tensor) -> Dict[str, Union[Tensor, List[Tensor]]]:
        skips: List[Tensor] = []
        encoder_features: List[Tensor] = []
        decoder_features: List[Tensor] = []
        seg_outputs: List[Tensor] = []

        out = x
        for d in range(self.num_pool):
            out = self.conv_blocks_context[d](out)
            skips.append(out)
            encoder_features.append(out)
            if not self.convolutional_pooling:
                out = self.td[d](out)

        out = self.conv_blocks_context[-1](out)
        bottleneck = out
        encoder_features.append(out)

        for u in range(self.num_pool):
            out = self.tu[u](out)
            skip = skips[-(u + 1)]

            # nnU-Net normally configures patch/stride so shapes match exactly.
            # This safeguard only handles odd-size inputs and does not alter the architecture.
            if out.shape[2:] != skip.shape[2:]:
                out = F.interpolate(
                    out, size=skip.shape[2:], mode="trilinear", align_corners=False
                )

            out = torch.cat((out, skip), dim=1)
            out = self.conv_blocks_localization[u](out)
            decoder_features.append(out)
            seg_outputs.append(self.seg_outputs[u](out))

        # seg_outputs order: low resolution -> full resolution.
        seg_logits = seg_outputs[-1]
        result: Dict[str, Union[Tensor, List[Tensor]]] = {
            "seg_logits": seg_logits,
            "bottleneck": bottleneck,
            "encoder_features": encoder_features,
            "decoder_features": decoder_features,
            "decoder_feature": out,
        }

        if self.do_ds:
            # Keep full-res as seg_logits. Auxiliary outputs are resized to full-res
            # for easier use by custom losses, but your current SegmentationLoss ignores them.
            full_size = seg_logits.shape[2:]
            aux = []
            for s in seg_outputs[:-1]:
                if s.shape[2:] != full_size:
                    s = F.interpolate(
                        s, size=full_size, mode="trilinear", align_corners=False
                    )
                aux.append(s)
            result["deep_supervision_logits"] = aux

        return result


class NNUNet3DBackbone(Generic_UNet):
    """
    Project-facing wrapper that keeps your train_seg.py API unchanged.

    Your train_seg.py imports:
        from Models.nnU_Net import NNUNet3DBackbone
    and expects forward() to return outputs["seg_logits"].
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 4,
        base_channels: int = 32,
        dropout_p: float = 0.0,
        deep_supervision: bool = False,
        num_pool: int = 5,
        num_conv_per_stage: int = 2,
        max_num_features: int = 320,
        pool_op_kernel_sizes: Optional[Sequence[MaybeTuple]] = None,
        conv_kernel_sizes: Optional[Sequence[MaybeTuple]] = None,
        convolutional_pooling: bool = True,
        convolutional_upsampling: bool = True,
    ) -> None:
        super().__init__(
            input_channels=in_channels,
            base_num_features=base_channels,
            num_classes=num_classes,
            num_pool=num_pool,
            num_conv_per_stage=num_conv_per_stage,
            feat_map_mul_on_downscale=2,
            conv_op=nn.Conv3d,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=nn.Dropout3d,
            dropout_op_kwargs={"p": float(dropout_p), "inplace": True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
            deep_supervision=deep_supervision,
            dropout_in_localization=False,
            weight_initializer=InitWeights_He(1e-2),
            pool_op_kernel_sizes=pool_op_kernel_sizes,
            conv_kernel_sizes=conv_kernel_sizes,
            upscale_logits=False,
            convolutional_pooling=convolutional_pooling,
            convolutional_upsampling=convolutional_upsampling,
            max_num_features=max_num_features,
        )

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)
        self.out_channels = int(max_num_features)

    def load_pretrained_weights(
        self,
        checkpoint_path: str,
        strict: bool = False,
        load_seg_head: bool = True,
        load_first_conv: bool = True,
        verbose: bool = True,
    ) -> Dict[str, int]:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = _extract_state_dict(checkpoint)
        state_dict = _clean_state_dict_keys(state_dict)

        own_state = self.state_dict()
        matched = OrderedDict()
        skipped_name = 0
        skipped_shape = 0
        skipped_policy = 0

        for key, value in state_dict.items():
            candidate_keys = [key]
            for prefix in ("backbone.", "nnunet.", "network.", "model."):
                if key.startswith(prefix):
                    candidate_keys.append(key[len(prefix) :])

            loaded_or_skipped = False
            for candidate_key in candidate_keys:
                if not load_seg_head and _is_seg_head_key(candidate_key):
                    skipped_policy += 1
                    loaded_or_skipped = True
                    break
                if not load_first_conv and _is_first_conv_key(candidate_key):
                    skipped_policy += 1
                    loaded_or_skipped = True
                    break
                if candidate_key not in own_state:
                    continue
                if tuple(own_state[candidate_key].shape) != tuple(value.shape):
                    skipped_shape += 1
                    loaded_or_skipped = True
                    break
                matched[candidate_key] = value
                loaded_or_skipped = True
                break

            if not loaded_or_skipped:
                skipped_name += 1

        missing, unexpected = self.load_state_dict(matched, strict=False)
        info = {
            "loaded": len(matched),
            "skipped_name": skipped_name,
            "skipped_shape": skipped_shape,
            "skipped_policy": skipped_policy,
            "missing_after_load": len(missing),
            "unexpected_after_load": len(unexpected),
        }

        if strict and (len(missing) > 0 or len(unexpected) > 0):
            raise RuntimeError(
                f"Strict loading failed: missing={len(missing)}, unexpected={len(unexpected)}"
            )

        if verbose:
            print(
                "[NNUNet3DBackbone / Generic_UNet] load_pretrained_weights | "
                f"loaded={info['loaded']} | "
                f"skipped_name={info['skipped_name']} | "
                f"skipped_shape={info['skipped_shape']} | "
                f"skipped_policy={info['skipped_policy']} | "
                f"missing_after_load={info['missing_after_load']} | "
                f"unexpected_after_load={info['unexpected_after_load']}"
            )
        return info


def _extract_state_dict(checkpoint: Any) -> Dict[str, Tensor]:
    if isinstance(checkpoint, dict):
        for key in (
            "model_state_dict",
            "state_dict",
            "network_weights",
            "model",
            "net",
            "params",
        ):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        if len(checkpoint) > 0 and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint  # type: ignore[return-value]
    raise ValueError(
        "Cannot find a valid state_dict. Expected model_state_dict/state_dict/"
        "network_weights/model/net/params, or a pure state_dict."
    )


def _clean_state_dict_keys(state_dict: Dict[str, Tensor]) -> Dict[str, Tensor]:
    cleaned = OrderedDict()
    prefixes = ("module.", "model.", "network.", "net.")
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
    return (
        key.startswith("seg_outputs")
        or key.startswith("seg_head")
        or key.startswith("seg_heads")
        or ".seg_outputs." in key
        or ".seg_head." in key
        or ".seg_heads." in key
    )


def _is_first_conv_key(key: str) -> bool:
    # First conv in the first context block.
    return key.startswith("conv_blocks_context.0.blocks.0.conv")


def build_nnunet3d_backbone(
    in_channels: int = 4,
    num_classes: int = 4,
    base_channels: int = 32,
    pretrained_path: Optional[str] = None,
    load_seg_head: bool = True,
    verbose: bool = True,
) -> NNUNet3DBackbone:
    model = NNUNet3DBackbone(
        in_channels=in_channels, num_classes=num_classes, base_channels=base_channels
    )
    if pretrained_path:
        model.load_pretrained_weights(
            pretrained_path, load_seg_head=load_seg_head, verbose=verbose
        )
    return model
