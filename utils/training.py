from __future__ import annotations
import csv
import itertools
from pathlib import Path
import random
from typing import Any, Dict
import numpy as np
import torch
import torch.nn as nn


def get_seg_logits(outputs):
    if isinstance(outputs, dict):
        return outputs["seg_logits"]
    if torch.is_tensor(outputs):
        return outputs
    raise TypeError(f"Unsupported outputs type: {type(outputs)}")


def append_log_csv(log_path: Path, row: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    write_header = not log_path.exists()

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def binary_dice_score(
    pred_mask: torch.Tensor, target_mask: torch.Tensor, smooth: float = 1e-5
) -> float:
    pred_mask = pred_mask.float()
    target_mask = target_mask.float()

    intersection = torch.sum(pred_mask * target_mask)
    denominator = torch.sum(pred_mask) + torch.sum(target_mask)

    dice = (2.0 * intersection + smooth) / (denominator + smooth)

    return float(dice.detach().cpu().item())


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


@torch.no_grad()
def sliding_window_logits(
    model,
    data,
    device,
    roi_size=(64, 64, 64),
    overlap=0.5,
    sw_batch_size=1,
    use_amp=False,
):
    """Full-volume inference; float32 Gaussian blending on CPU, patches on device.

    Padding is removed before returning [1,C,D,H,W] logits. The final edge
    window is explicitly included so every voxel receives a positive weight.
    """
    if data.ndim != 5 or data.shape[0] != 1:
        raise ValueError("Sliding-window evaluation requires one 3D case per batch.")
    roi = tuple(int(v) for v in roi_size)
    if len(roi) != 3 or min(roi) <= 0 or not 0 <= overlap < 1 or sw_batch_size < 1:
        raise ValueError("Invalid ROI, overlap or sliding-window batch size.")
    data = data.detach().to(device="cpu", dtype=torch.float32)
    original = tuple(data.shape[2:])
    pads = [max(0, r - n) for r, n in zip(roi, original)]
    data = torch.nn.functional.pad(data, (0, pads[2], 0, pads[1], 0, pads[0]))
    axes = []
    for n, r in zip(data.shape[2:], roi):
        step = max(1, int(r * (1 - overlap)))
        starts = list(range(0, n - r + 1, step))
        if starts[-1] != n - r:
            starts.append(n - r)
        axes.append(starts)
    weight = torch.ones(roi, dtype=torch.float32)
    for axis, r in enumerate(roi):
        coord = torch.arange(r, dtype=torch.float32) - (r - 1) / 2
        g = torch.exp(-0.5 * (coord / (r * 0.125)) ** 2)
        shape = [1, 1, 1]
        shape[axis] = r
        weight *= g.reshape(shape)
    weight = (weight / weight.max()).clamp_min(1e-6)
    positions = list(itertools.product(*axes))
    total = None
    norm = torch.zeros(tuple(data.shape[2:]), dtype=torch.float32)
    for offset in range(0, len(positions), sw_batch_size):
        group = positions[offset : offset + sw_batch_size]
        windows = [tuple(slice(p, p + r) for p, r in zip(pos, roi)) for pos in group]
        patches = torch.cat([data[(slice(None), slice(None)) + w] for w in windows]).to(
            device
        )
        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            logits = get_seg_logits(model(patches))
        if tuple(logits.shape[2:]) != roi or logits.shape[0] != len(group):
            raise ValueError(
                "Model logits must have the same spatial size as each input patch."
            )
        logits = logits.detach().to(device="cpu", dtype=torch.float32)
        if total is None:
            total = torch.zeros(
                (1, logits.shape[1], *data.shape[2:]), dtype=torch.float32
            )
        for index, w in enumerate(windows):
            total[(0, slice(None)) + w] += logits[index] * weight
            norm[w] += weight
    total /= norm[None, None]
    return total[:, :, : original[0], : original[1], : original[2]].contiguous()


def tensor_to_float(x: Any) -> float:
    if torch.is_tensor(x):
        return float(x.detach().cpu().item())

    return float(x)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model
