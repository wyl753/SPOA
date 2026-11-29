from __future__ import annotations

import os

# =========================================================
# OpenMP settings: keep before numpy / torch imports
# =========================================================
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from utils.training import (
    append_log_csv,
    binary_dice_score,
    set_seed,
    sliding_window_logits,
    tensor_to_float,
    unwrap_model,
)

PROJECT_ROOT = Path(__file__).resolve().parent
from Data import dataloaders_brats, dataloaders_ucsf_pdgm, dataloaders_zzu
from Data.clinical_selection import (
    ClinicalSelectionCollator,
    attach_selection,
    catalog as clinical_catalog,
    check_checkpoint_selection,
    configure_clinical_args,
    selection_from_args,
)
from Metrics.losses import CoxPrognosisLoss, SegmentationLoss
from Models.seg_surv_spoa_model import SegSurvSPOAModel


# =========================================================
# 1. Reproducibility / common helpers
# =========================================================


def move_target_to_device(target: Any, device: torch.device) -> Any:
    if isinstance(target, dict):
        return {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in target.items()
        }
    if torch.is_tensor(target):
        return target.to(device, non_blocking=True)
    return target


def get_seg_target(target: Any) -> torch.Tensor:
    if isinstance(target, dict):
        if "seg" not in target:
            raise KeyError("target 中缺少 'seg'")
        return target["seg"]
    if torch.is_tensor(target):
        return target
    raise TypeError(f"Unsupported target type: {type(target)}")


def get_seg_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "seg_logits" not in outputs:
            raise KeyError("outputs 中缺少 'seg_logits'")
        return outputs["seg_logits"]
    if torch.is_tensor(outputs):
        return outputs
    raise TypeError(f"Unsupported outputs type: {type(outputs)}")


def get_case_ids(target: Dict[str, Any]) -> List[str]:
    case_ids = target.get("case_id", [])
    if isinstance(case_ids, str):
        return [case_ids]
    if isinstance(case_ids, (list, tuple)):
        return [str(x) for x in case_ids]
    if torch.is_tensor(case_ids):
        return [str(x) for x in case_ids.detach().cpu().tolist()]
    return [str(case_ids)]


def parse_patch_size(value: str) -> List[int]:
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]

    value = str(value).replace("x", ",").replace("X", ",")
    parts = [p.strip() for p in value.split(",") if p.strip()]

    if len(parts) == 1:
        return [int(parts[0])] * 3
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--patch-size 应为 128 或 128,128,128")
    return [int(p) for p in parts]


def parse_dataset(value: str) -> str:
    aliases = {
        "brats": "BraTS",
        "brats2020": "BraTS",
        "ucsf": "UCSF",
        "ucsf-pdgm": "UCSF",
        "ucsf_pdgm": "UCSF",
        "zzu": "ZZU",
    }
    try:
        return aliases[value.strip().lower()]
    except KeyError:
        raise argparse.ArgumentTypeError("--dataset must be BraTS, UCSF or ZZU")


# =========================================================
# 2. BraTS survival table fallback
#    ZZU dataloader already directly returns all survival/clinical targets.
# =========================================================
def _find_first_existing_column(
    df: pd.DataFrame, candidates: Sequence[str]
) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def parse_survival_days_and_event(x: Any) -> Tuple[Optional[float], Optional[int]]:
    """
    Examples:
        'ALIVE (361 days later)' -> event=0
        '289'                    -> event=1
    """
    if pd.isna(x):
        return None, None

    s = str(x).strip()
    if s == "":
        return None, None

    nums = re.findall(r"\d+(?:\.\d+)?", s)
    if len(nums) == 0:
        return None, None

    days = float(nums[0])
    lower = s.lower()
    event = 0 if ("alive" in lower or "censor" in lower) else 1
    return days, event


def encode_eor(eor: Any) -> np.ndarray:
    if pd.isna(eor):
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    s = str(eor).strip().upper()
    if s == "GTR":
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if s == "STR":
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)

    return np.array([0.0, 0.0, 1.0], dtype=np.float32)


class BraTSSurvivalClinicalTable:
    """
    Fallback parser for BraTS survival_info.csv.

    clinical vector:
        [age_z, EOR_GTR, EOR_STR, EOR_unknown]

    If your BraTS dataloader already returns:
        clinical / os_months / death / has_survival
    this table will not overwrite them.
    """

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Survival CSV not found: {self.csv_path}")

        self.records = self._load(self.csv_path)
        self.age_mean = 0.0
        self.age_std = 1.0

    def _load(self, csv_path: Path) -> Dict[str, Dict[str, Any]]:
        df = pd.read_csv(csv_path)

        id_col = _find_first_existing_column(
            df,
            [
                "Brats20ID",
                "BraTS20ID",
                "BraTS_2020_subject_ID",
                "BraTS2020_ID",
                "ID",
                "SubjectID",
            ],
        )
        age_col = _find_first_existing_column(df, ["Age", "age"])
        survival_col = _find_first_existing_column(
            df, ["Survival_days", "Survival", "OS", "OS_days"]
        )
        eor_col = _find_first_existing_column(
            df, ["Extent_of_Resection", "Resection", "EOR"]
        )
        event_col = _find_first_existing_column(
            df, ["Death", "death", "Event", "event", "OS_event"]
        )

        if id_col is None or survival_col is None:
            raise ValueError(
                f"Missing ID/survival column in {csv_path}. "
                f"Columns={list(df.columns)}"
            )

        records: Dict[str, Dict[str, Any]] = {}

        for _, row in df.iterrows():
            case_id = str(row[id_col]).strip()
            if case_id == "" or case_id.lower() == "nan":
                continue

            days, inferred_event = parse_survival_days_and_event(row[survival_col])
            if days is None or days <= 0:
                continue

            if event_col is not None and not pd.isna(row[event_col]):
                raw_event = float(row[event_col])
                event = int(raw_event)
            else:
                event = int(inferred_event)

            if event not in (0, 1):
                continue

            age = (
                float(row[age_col])
                if age_col is not None and not pd.isna(row[age_col])
                else -1.0
            )
            eor = encode_eor(row[eor_col]) if eor_col is not None else encode_eor(None)

            records[case_id] = {
                "age": age,
                "eor": eor,
                "survival_days": float(days),
                "os_months": float(days) / 30.4375,
                "death": int(event),
                "has_survival": 1,
            }

        print(
            f"[BraTSSurvivalClinicalTable] Loaded {len(records)} records "
            f"from {csv_path}"
        )
        return records

    def fit_age_stats(self, case_ids: Sequence[str]) -> None:
        ages = []

        for cid in case_ids:
            rec = self.records.get(str(cid))
            if rec is not None and rec["age"] > 0:
                ages.append(float(rec["age"]))

        if ages:
            arr = np.asarray(ages, dtype=np.float32)
            self.age_mean = float(arr.mean())
            self.age_std = float(arr.std() + 1e-8)

        print(
            "[BraTSSurvivalClinicalTable] "
            f"Age mean/std from train split: "
            f"{self.age_mean:.3f}/{self.age_std:.3f}"
        )

    def make_batch(
        self, case_ids: Sequence[str], device: torch.device
    ) -> Dict[str, torch.Tensor]:
        clinical_rows = []
        os_months = []
        survival_days = []
        death = []
        has_survival = []

        for cid in case_ids:
            rec = self.records.get(str(cid))

            if rec is None:
                age_z = 0.0
                eor = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                clinical_rows.append(
                    np.concatenate([np.array([age_z], dtype=np.float32), eor], axis=0)
                )
                os_months.append(-1.0)
                survival_days.append(-1.0)
                death.append(0.0)
                has_survival.append(0.0)
                continue

            age_z = (
                (float(rec["age"]) - self.age_mean) / self.age_std
                if rec["age"] > 0
                else 0.0
            )
            clinical_rows.append(
                np.concatenate(
                    [
                        np.array([age_z], dtype=np.float32),
                        rec["eor"].astype(np.float32),
                    ],
                    axis=0,
                )
            )
            os_months.append(float(rec["os_months"]))
            survival_days.append(float(rec["survival_days"]))
            death.append(float(rec["death"]))
            has_survival.append(1.0)

        return {
            "clinical": torch.tensor(
                np.stack(clinical_rows, axis=0), dtype=torch.float32, device=device
            ),
            "os_months": torch.tensor(os_months, dtype=torch.float32, device=device),
            "survival_days": torch.tensor(
                survival_days, dtype=torch.float32, device=device
            ),
            "death": torch.tensor(death, dtype=torch.float32, device=device),
            "has_survival": torch.tensor(
                has_survival, dtype=torch.float32, device=device
            ),
        }


def get_case_ids_from_dataset(loader: torch.utils.data.DataLoader) -> List[str]:
    dataset = loader.dataset

    if hasattr(dataset, "cases"):
        case_ids = []
        for c in dataset.cases:
            if isinstance(c, dict):
                cid = c.get("case_id", c.get("id", None))
                if cid is not None:
                    case_ids.append(str(cid))
        return case_ids

    return []


def ensure_survival_target(
    target: Dict[str, Any],
    dataset: str,
    device: torch.device,
    brats_survival_table: Optional[BraTSSurvivalClinicalTable],
) -> Dict[str, Any]:
    """
    Unified interface used by train/validation/prediction:

        target["clinical"]
        target["os_months"]
        target["death"]
        target["has_survival"]

    ZZU dataloader already provides all of them.
    BraTS uses dataloader values when available, otherwise falls back
    to BraTSSurvivalClinicalTable.
    """
    required = ("clinical", "os_months", "death", "has_survival")

    if all(k in target for k in required):
        return target

    if dataset != "BraTS":
        missing = [k for k in required if k not in target]
        raise KeyError(f"{dataset} dataloader target 缺少必要字段: {missing}")

    if brats_survival_table is None:
        raise RuntimeError(
            "BraTS target 缺少 survival/clinical 字段，" "且 brats_survival_table=None"
        )

    case_ids = get_case_ids(target)
    target.update(brats_survival_table.make_batch(case_ids, device=device))
    return target


# =========================================================
# 3. Metrics: survival + segmentation
# =========================================================
def harrell_c_index(
    times: Sequence[float], events: Sequence[int], risks: Sequence[float]
) -> float:
    """
    Larger risk means shorter survival / higher hazard.
    """
    times = np.asarray(times, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    risks = np.asarray(risks, dtype=np.float64)

    permissible = 0.0
    concordant = 0.0
    n = len(times)

    for i in range(n):
        if events[i] != 1:
            continue

        for j in range(n):
            if times[i] < times[j]:
                permissible += 1.0

                if risks[i] > risks[j]:
                    concordant += 1.0
                elif risks[i] == risks[j]:
                    concordant += 0.5

    if permissible == 0:
        return 0.0

    return float(concordant / permissible)


def prepare_seg_label(label: torch.Tensor, dataset: str) -> torch.Tensor:
    label = label.long()

    if dataset in {"BraTS", "UCSF"}:
        return torch.where(label == 4, torch.full_like(label, 3), label)

    if dataset == "ZZU":
        return label

    raise ValueError(f"Unsupported dataset: {dataset}")


def region_dice_score(
    pred: torch.Tensor, target: torch.Tensor, dataset: str
) -> Dict[str, float]:
    """
    BraTS:
        0 background
        1 NCR/NET
        2 ED
        3 ET
        WT = 1+2+3
        TC = 1+3
        ET = 3

    ZZU:
        0 background
        1 WT excluding TC
        2 TC
        WT = 1+2
        TC = 2
    """
    pred = prepare_seg_label(pred, dataset)
    target = prepare_seg_label(target, dataset)

    if dataset in {"BraTS", "UCSF"}:
        dice_wt = binary_dice_score(pred > 0, target > 0)
        dice_tc = binary_dice_score(
            (pred == 1) | (pred == 3), (target == 1) | (target == 3)
        )
        dice_et = binary_dice_score(pred == 3, target == 3)
        mean_dice = float((dice_wt + dice_tc + dice_et) / 3.0)

        return {
            "dice_wt": dice_wt,
            "dice_tc": dice_tc,
            "dice_et": dice_et,
            "mean_dice": mean_dice,
        }

    if dataset == "ZZU":
        dice_wt = binary_dice_score(pred > 0, target > 0)
        dice_tc = binary_dice_score(pred == 2, target == 2)
        mean_dice = float((dice_wt + dice_tc) / 2.0)

        return {"dice_wt": dice_wt, "dice_tc": dice_tc, "mean_dice": mean_dice}

    raise ValueError(f"Unsupported dataset: {dataset}")


# =========================================================
# 4. Strategy control
# =========================================================
def set_spoa_adapter_enabled(model: nn.Module, enabled: bool) -> None:
    """
    Keep the prognosis architecture identical across the three strategies.

    enabled=False:
        orthogonal residual adapter is disabled;
        token_proj remains trainable so prognosis still receives backbone feature.

    enabled=True:
        SPOA residual adapter + alpha are trainable.
    """
    real_model = unwrap_model(model)

    if not hasattr(real_model, "spoa"):
        return

    spoa = real_model.spoa

    if hasattr(spoa, "adapter"):
        for p in spoa.adapter.parameters():
            p.requires_grad = bool(enabled)

    if hasattr(spoa, "alpha"):
        with torch.no_grad():
            if not enabled:
                spoa.alpha.fill_(0.0)
        spoa.alpha.requires_grad = bool(enabled)


def configure_training_strategy(model: nn.Module, strategy: str) -> None:
    """
    freeze:
        freeze segmentation-trained backbone
        disable SPOA residual adapter
        train prognosis modules only

    finetune:
        unfreeze whole segmentation backbone
        disable SPOA residual adapter
        survival loss can update the backbone directly

    spoa:
        unfreeze backbone
        enable SPOA orthogonal residual adapter
        combine survival loss + segmentation preservation loss
    """
    real_model = unwrap_model(model)
    strategy = strategy.lower()

    if strategy == "freeze":
        if hasattr(real_model, "freeze_backbone"):
            real_model.freeze_backbone()
        else:
            for p in real_model.backbone.parameters():
                p.requires_grad = False

        set_spoa_adapter_enabled(real_model, False)

    elif strategy == "finetune":
        if hasattr(real_model, "unfreeze_backbone"):
            real_model.unfreeze_backbone()
        else:
            for p in real_model.backbone.parameters():
                p.requires_grad = True

        set_spoa_adapter_enabled(real_model, False)

    elif strategy == "spoa":
        if hasattr(real_model, "unfreeze_backbone"):
            real_model.unfreeze_backbone()
        else:
            for p in real_model.backbone.parameters():
                p.requires_grad = True

        set_spoa_adapter_enabled(real_model, True)

    else:
        raise ValueError("--strategy must be one of: freeze, finetune, spoa")

    print(f"[Strategy] {strategy}")
    print(
        f"  backbone trainable params: "
        f"{sum(p.numel() for p in real_model.backbone.parameters() if p.requires_grad):,}"
    )


def effective_lambda_seg(args: argparse.Namespace) -> float:
    """
    For a clean three-way comparison:
        freeze   -> no segmentation auxiliary optimization needed
        finetune -> pure unconstrained downstream adaptation
        spoa     -> segmentation-preserving loss is part of SPOA training
    """
    if args.strategy in {"freeze", "finetune"}:
        return 0.0
    return float(args.lambda_seg)


def backward_with_spoa_gradient_projection(
    model: nn.Module,
    loss_cox: torch.Tensor,
    loss_seg: torch.Tensor,
    total_loss: torch.Tensor,
    lambda_cox: float,
    lambda_seg: float,
    spoa_grad_rho: float = 1.0,
    use_amp: bool = False,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """
    Backward pass for SPOA with GLOBAL gradient orthogonal projection.

    Only the segmentation backbone is constrained.  Prognosis-specific
    modules (SPOA adapter, D-ITH, clinical encoder, fusion and risk head)
    keep the ordinary gradient from ``total_loss``.

    For all trainable backbone parameters, concatenate the Cox gradients
    conceptually into g_cox and the segmentation gradients into g_seg, then
    remove the component of g_cox parallel to g_seg:

        g_cox_perp = g_cox
                     - <g_cox, g_seg> / (||g_seg||^2 + eps) * g_seg

    The final backbone gradient is:

        g_backbone = g_cox_perp + g_seg

    ``lambda_cox`` and ``lambda_seg`` are applied BEFORE gradient extraction,
    so the replacement gradient is exactly on the same scale as total_loss.

    When AMP is enabled, all three gradient computations use the SAME
    GradScaler scale.  The replacement backbone gradients therefore remain
    scaled and are safely handled by scaler.unscale_/scaler.step afterwards.
    """
    real_model = unwrap_model(model)

    if not hasattr(real_model, "backbone"):
        raise AttributeError("SPOA gradient projection requires model.backbone")

    backbone_params = [p for p in real_model.backbone.parameters() if p.requires_grad]

    if not backbone_params:
        # Defensive fallback; normally strategy=spoa always unfreezes backbone.
        if use_amp:
            if scaler is None:
                raise RuntimeError("AMP enabled but scaler is None")
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()
        return {
            "applied": 0.0,
            "cos_before": 0.0,
            "cos_after": 0.0,
            "projection_coeff": 0.0,
            "cox_norm": 0.0,
            "seg_norm": 0.0,
            "cox_perp_norm": 0.0,
            "perp_to_seg_ratio": 0.0,
            "cap_scale": 1.0,
            "used_cox_perp_norm": 0.0,
            "used_perp_to_seg_ratio": 0.0,
        }

    weighted_cox = float(lambda_cox) * loss_cox
    weighted_seg = float(lambda_seg) * loss_seg

    if use_amp:
        if scaler is None:
            raise RuntimeError("AMP enabled but scaler is None")
        cox_for_grad = scaler.scale(weighted_cox)
        seg_for_grad = scaler.scale(weighted_seg)
        total_for_backward = scaler.scale(total_loss)
    else:
        cox_for_grad = weighted_cox
        seg_for_grad = weighted_seg
        total_for_backward = total_loss

    # 1) Extract task-specific gradients on the backbone only.
    # retain_graph=True is required because the ordinary backward pass below
    # is still needed for all prognosis-specific parameters.
    grads_cox = torch.autograd.grad(
        cox_for_grad, backbone_params, retain_graph=True, allow_unused=True
    )
    grads_seg = torch.autograd.grad(
        seg_for_grad, backbone_params, retain_graph=True, allow_unused=True
    )

    # 2) Ordinary backward first: this correctly fills gradients for every
    # non-backbone module.  Backbone gradients are overwritten below.
    total_for_backward.backward()

    device = backbone_params[0].device
    dot = torch.zeros((), device=device, dtype=torch.float32)
    cox_sq = torch.zeros((), device=device, dtype=torch.float32)
    seg_sq = torch.zeros((), device=device, dtype=torch.float32)

    for g_cox, g_seg in zip(grads_cox, grads_seg):
        if g_cox is not None:
            gc = g_cox.detach().float()
            cox_sq = cox_sq + torch.sum(gc * gc)
        if g_seg is not None:
            gs = g_seg.detach().float()
            seg_sq = seg_sq + torch.sum(gs * gs)
        if g_cox is not None and g_seg is not None:
            dot = dot + torch.sum(g_cox.detach().float() * g_seg.detach().float())

    # If segmentation gradient is numerically zero, there is no reference
    # direction to project against. Keep the ordinary total gradient.
    seg_sq_value = float(seg_sq.detach().cpu().item())
    if seg_sq_value <= eps:
        return {
            "applied": 0.0,
            "cos_before": 0.0,
            "cos_after": 0.0,
            "projection_coeff": 0.0,
            "cox_norm": 0.0,
            "seg_norm": 0.0,
            "cox_perp_norm": 0.0,
            "perp_to_seg_ratio": 0.0,
            "cap_scale": 1.0,
            "used_cox_perp_norm": 0.0,
            "used_perp_to_seg_ratio": 0.0,
        }

    coeff = dot / (seg_sq + float(eps))

    # 3) Build the globally orthogonal Cox gradient first.
    # Do NOT assign p.grad yet because we need the GLOBAL projected
    # Cox norm before applying the magnitude cap.
    projected_cox_grads = []
    proj_cox_sq = torch.zeros((), device=device, dtype=torch.float32)
    dot_after = torch.zeros((), device=device, dtype=torch.float32)

    for g_cox, g_seg in zip(grads_cox, grads_seg):
        if g_cox is None and g_seg is None:
            projected_cox_grads.append(None)
            continue

        if g_cox is None:
            projected_cox = torch.zeros_like(g_seg)
        elif g_seg is None:
            projected_cox = g_cox
        else:
            projected_cox = g_cox - coeff.to(dtype=g_cox.dtype) * g_seg

        projected_cox_grads.append(projected_cox)

        pc = projected_cox.detach().float()
        proj_cox_sq = proj_cox_sq + torch.sum(pc * pc)
        if g_seg is not None:
            dot_after = dot_after + torch.sum(pc * g_seg.detach().float())

    cox_norm = torch.sqrt(cox_sq + float(eps))
    seg_norm = torch.sqrt(seg_sq + float(eps))
    proj_cox_norm = torch.sqrt(proj_cox_sq + float(eps))

    cos_before = dot / (cox_norm * seg_norm + float(eps))
    cos_after = dot_after / (proj_cox_norm * seg_norm + float(eps))

    raw_perp_to_seg_ratio = proj_cox_norm / (seg_norm + float(eps))

    # 4) Magnitude protection for the segmentation-trained backbone.
    # rho=1.0 means:
    #     ||used g_cox_perp|| <= ||g_seg||
    # rho<=0 disables the magnitude cap while keeping orthogonal projection.
    if float(spoa_grad_rho) > 0:
        rho_tensor = torch.as_tensor(
            float(spoa_grad_rho), device=device, dtype=torch.float32
        )
        cap_scale = torch.minimum(
            torch.ones((), device=device, dtype=torch.float32),
            rho_tensor * seg_norm / (proj_cox_norm + float(eps)),
        )
    else:
        cap_scale = torch.ones((), device=device, dtype=torch.float32)

    used_proj_cox_norm = proj_cox_norm * cap_scale
    used_perp_to_seg_ratio = used_proj_cox_norm / (seg_norm + float(eps))

    # 5) Replace ONLY backbone gradients by
    #        g_seg + cap_scale * g_cox_perp
    # Prognosis-specific modules retain the ordinary total-loss gradient
    # produced by total_for_backward.backward() above.
    for p, projected_cox, g_seg in zip(backbone_params, projected_cox_grads, grads_seg):
        if projected_cox is None and g_seg is None:
            p.grad = None
            continue

        if projected_cox is None:
            used_projected_cox = torch.zeros_like(g_seg)
        else:
            used_projected_cox = projected_cox * cap_scale.to(dtype=projected_cox.dtype)

        if g_seg is None:
            final_grad = used_projected_cox
        else:
            final_grad = used_projected_cox + g_seg

        p.grad = final_grad.detach()

    return {
        "applied": 1.0,
        "cos_before": float(cos_before.detach().cpu().item()),
        "cos_after": float(cos_after.detach().cpu().item()),
        "projection_coeff": float(coeff.detach().cpu().item()),
        "cox_norm": float(cox_norm.detach().cpu().item()),
        "seg_norm": float(seg_norm.detach().cpu().item()),
        "cox_perp_norm": float(proj_cox_norm.detach().cpu().item()),
        "perp_to_seg_ratio": float(raw_perp_to_seg_ratio.detach().cpu().item()),
        "cap_scale": float(cap_scale.detach().cpu().item()),
        "used_cox_perp_norm": float(used_proj_cox_norm.detach().cpu().item()),
        "used_perp_to_seg_ratio": float(used_perp_to_seg_ratio.detach().cpu().item()),
    }


# =========================================================
# 5. Training / validation
# =========================================================
def train_one_epoch(
    model: nn.Module,
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    cox_loss_fn: nn.Module,
    seg_loss_fn: Optional[nn.Module],
    dataset: str,
    brats_survival_table: Optional[BraTSSurvivalClinicalTable],
    epoch: int,
    lambda_cox: float,
    lambda_seg: float,
    strategy: str,
    spoa_grad_rho: float = 1.0,
    use_gt_dith_mask: bool = False,
    use_amp: bool = False,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    grad_clip: float = 0.0,
) -> Dict[str, float]:
    model.train()
    if strategy.lower() == "freeze":
        unwrap_model(model).backbone.eval()
    t0 = time.time()

    loss_list: List[float] = []
    cox_list: List[float] = []
    seg_list: List[float] = []
    valid_n_list: List[float] = []
    event_n_list: List[float] = []
    spoa_grad_cos_before_list: List[float] = []
    spoa_grad_cos_after_list: List[float] = []
    spoa_grad_cox_norm_list: List[float] = []
    spoa_grad_seg_norm_list: List[float] = []
    spoa_grad_cox_perp_norm_list: List[float] = []
    spoa_grad_perp_to_seg_ratio_list: List[float] = []
    spoa_grad_cap_scale_list: List[float] = []
    spoa_grad_used_cox_perp_norm_list: List[float] = []
    spoa_grad_used_perp_to_seg_ratio_list: List[float] = []

    if lambda_seg > 0 and seg_loss_fn is None:
        raise RuntimeError("lambda_seg > 0 but seg_loss_fn is None")

    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device, non_blocking=True)
        target = move_target_to_device(target, device)

        if not isinstance(target, dict):
            raise TypeError("Survival training requires dict target.")

        target = ensure_survival_target(
            target=target,
            dataset=dataset,
            device=device,
            brats_survival_table=brats_survival_table,
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(
                data,
                clinical=target["clinical"],
                seg_target=(target["seg"] if use_gt_dith_mask else None),
            )

            loss_cox, cox_dict = cox_loss_fn(outputs, target)

            if seg_loss_fn is not None and lambda_seg > 0:
                loss_seg, _ = seg_loss_fn(outputs, target)
            else:
                loss_seg = loss_cox * 0.0

            total_loss = float(lambda_cox) * loss_cox + float(lambda_seg) * loss_seg

        # -------------------------------------------------
        # SPOA gradient orthogonal projection
        # -------------------------------------------------
        # Only strategy=spoa uses the projected Cox gradient on the
        # segmentation backbone. freeze/finetune keep their original
        # backward behavior unchanged.
        if strategy.lower() == "spoa" and lambda_seg > 0:
            grad_proj_stats = backward_with_spoa_gradient_projection(
                model=model,
                loss_cox=loss_cox,
                loss_seg=loss_seg,
                total_loss=total_loss,
                lambda_cox=lambda_cox,
                lambda_seg=lambda_seg,
                spoa_grad_rho=spoa_grad_rho,
                use_amp=use_amp,
                scaler=scaler,
            )
            if grad_proj_stats["applied"] > 0.5:
                spoa_grad_cos_before_list.append(grad_proj_stats["cos_before"])
                spoa_grad_cos_after_list.append(grad_proj_stats["cos_after"])
                spoa_grad_cox_norm_list.append(grad_proj_stats["cox_norm"])
                spoa_grad_seg_norm_list.append(grad_proj_stats["seg_norm"])
                spoa_grad_cox_perp_norm_list.append(grad_proj_stats["cox_perp_norm"])
                spoa_grad_perp_to_seg_ratio_list.append(
                    grad_proj_stats["perp_to_seg_ratio"]
                )
                spoa_grad_cap_scale_list.append(grad_proj_stats["cap_scale"])
                spoa_grad_used_cox_perp_norm_list.append(
                    grad_proj_stats["used_cox_perp_norm"]
                )
                spoa_grad_used_perp_to_seg_ratio_list.append(
                    grad_proj_stats["used_perp_to_seg_ratio"]
                )
        else:
            if use_amp:
                assert scaler is not None
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()

        if use_amp:
            assert scaler is not None

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()
        else:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

        loss_list.append(tensor_to_float(total_loss))
        cox_list.append(tensor_to_float(loss_cox))
        seg_list.append(tensor_to_float(loss_seg))
        valid_n_list.append(float(cox_dict.get("cox_valid_n", 0.0)))
        event_n_list.append(float(cox_dict.get("cox_event_n", 0.0)))

        elapsed = time.time() - t0
        progress = 100.0 * (batch_idx + 1) / max(1, len(train_loader))

        print(
            "\rTrain Epoch: {} [{}/{} ({:.1f}%)]\t"
            "Loss: {:.6f}\tCox: {:.6f}\tSeg: {:.6f}\t"
            "Time: {:.1f}s".format(
                epoch,
                batch_idx + 1,
                len(train_loader),
                progress,
                loss_list[-1],
                cox_list[-1],
                seg_list[-1],
                elapsed,
            ),
            end="" if batch_idx + 1 < len(train_loader) else "\n",
        )

    if strategy.lower() == "spoa" and spoa_grad_cos_before_list:
        print(
            f"[SPOA-GOP] Epoch {epoch} | "
            f"cos_before={np.mean(spoa_grad_cos_before_list):.6f} | "
            f"cos_after={np.mean(spoa_grad_cos_after_list):.6f} | "
            f"cox_norm={np.mean(spoa_grad_cox_norm_list):.6e} | "
            f"seg_norm={np.mean(spoa_grad_seg_norm_list):.6e} | "
            f"cox_perp_norm={np.mean(spoa_grad_cox_perp_norm_list):.6e} | "
            f"raw_perp/seg={np.mean(spoa_grad_perp_to_seg_ratio_list):.6f} | "
            f"rho={spoa_grad_rho:.3f} | "
            f"cap_scale={np.mean(spoa_grad_cap_scale_list):.6f} | "
            f"used_perp_norm={np.mean(spoa_grad_used_cox_perp_norm_list):.6e} | "
            f"used_perp/seg={np.mean(spoa_grad_used_perp_to_seg_ratio_list):.6f}"
        )

    return {
        "loss": float(np.mean(loss_list)) if loss_list else 0.0,
        "loss_cox": float(np.mean(cox_list)) if cox_list else 0.0,
        "loss_seg": float(np.mean(seg_list)) if seg_list else 0.0,
        "cox_valid_n": float(np.mean(valid_n_list)) if valid_n_list else 0.0,
        "cox_event_n": float(np.mean(event_n_list)) if event_n_list else 0.0,
    }


@torch.no_grad()
def predict_full_case(model, data, target, device, loader, use_amp=False):
    """One patient risk = arithmetic mean of window log-risk outputs.

    This is patch-ensemble inference, not a whole-volume forward pass through
    the nonlinear risk head. It uses no ground-truth mask or outcome to select windows.
    Segmentation logits are Gaussian stitched separately on the full grid.
    """
    risks = []

    def predictor(patches):
        clinical = target["clinical"].to(device).expand(patches.shape[0], -1)
        outputs = model(patches, clinical=clinical)
        risks.append(outputs["risk_pred"].detach().float().cpu().view(-1))
        return {"seg_logits": outputs["seg_logits"]}

    logits = sliding_window_logits(
        predictor,
        data,
        device,
        use_amp=use_amp,
        **getattr(loader, "survival_inference", {}),
    )
    return {"seg_logits": logits, "risk_pred": torch.cat(risks).mean().view(1)}


def deterministic_export_loader(loader):
    dataset = copy.copy(loader.dataset)
    dataset.mode = "valid"
    dataset.augment = False
    if isinstance(dataset, dataloaders_zzu.ZZUSegSurvDataset):
        dataset.patch_size = None
    result = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=loader.collate_fn,
    )
    result.survival_inference = loader.survival_inference
    return result


def verify_segmentation_checkpoint(model, args, path):
    from Models.seg_surv_spoa_model import (
        _clean_state_dict_keys,
        _extract_state_dict,
        _is_seg_head_key,
    )

    checkpoint = torch.load(path, map_location="cpu")
    saved = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    for key in ("dataset", "model", "num_classes", "in_channels", "base_channels"):
        if key in saved and saved[key] != getattr(args, key):
            raise ValueError(
                f"Segmentation checkpoint {key}={saved[key]} != requested {getattr(args,key)}"
            )
    state = _clean_state_dict_keys(_extract_state_dict(checkpoint))
    own = model.backbone.state_dict()
    required = {k for k in own if args.load_seg_head or not _is_seg_head_key(k)}
    bad = [
        k
        for k in required
        if k not in state or tuple(state[k].shape) != tuple(own[k].shape)
    ]
    if bad:
        raise ValueError(f"Incomplete/incompatible segmentation checkpoint: {bad[:20]}")
    model.backbone.load_state_dict(
        {k: state[k] for k in required}, strict=args.load_seg_head
    )
    print(f"Verified segmentation initialization: {len(required)} tensors | {path}")


@torch.no_grad()
def validate(
    model: nn.Module,
    device: torch.device,
    loader: torch.utils.data.DataLoader,
    cox_loss_fn: nn.Module,
    dataset: str,
    brats_survival_table: Optional[BraTSSurvivalClinicalTable],
    epoch: int,
    split_name: str = "Val",
    use_amp: bool = False,
) -> Dict[str, float]:
    model.eval()
    t0 = time.time()

    loss_list: List[float] = []
    risks: List[float] = []
    times: List[float] = []
    events: List[int] = []

    dice_wt_list: List[float] = []
    dice_tc_list: List[float] = []
    dice_et_list: List[float] = []
    mean_dice_list: List[float] = []

    for batch_idx, (data, target) in enumerate(loader):
        data = data.cpu()
        target = move_target_to_device(target, torch.device("cpu"))

        if not isinstance(target, dict):
            raise TypeError("Survival validation requires dict target.")

        target = ensure_survival_target(
            target=target,
            dataset=dataset,
            device=torch.device("cpu"),
            brats_survival_table=brats_survival_table,
        )

        outputs = predict_full_case(model, data, target, device, loader, use_amp)

        risk_arr = outputs["risk_pred"].detach().float().view(-1).cpu().numpy()
        time_arr = target["os_months"].detach().float().view(-1).cpu().numpy()
        event_arr = target["death"].detach().float().view(-1).cpu().numpy()
        valid_arr = target["has_survival"].detach().float().view(-1).cpu().numpy()

        for r, t, e, hv in zip(risk_arr, time_arr, event_arr, valid_arr):
            if hv > 0.5 and t > 0:
                risks.append(float(r))
                times.append(float(t))
                events.append(int(e))

        seg_target = prepare_seg_label(get_seg_target(target).cpu(), dataset)
        seg_pred = torch.argmax(get_seg_logits(outputs), dim=1)

        region_metrics = region_dice_score(seg_pred, seg_target, dataset)

        dice_wt_list.append(region_metrics["dice_wt"])
        dice_tc_list.append(region_metrics["dice_tc"])
        mean_dice_list.append(region_metrics["mean_dice"])

        if dataset in {"BraTS", "UCSF"}:
            dice_et_list.append(region_metrics["dice_et"])

        elapsed = time.time() - t0
        running_c = harrell_c_index(times, events, risks) if len(times) >= 2 else 0.0
        progress = 100.0 * (batch_idx + 1) / max(1, len(loader))

        print(
            f"\r{split_name:5s} Epoch: {epoch} "
            f"[{batch_idx + 1}/{len(loader)} ({progress:.1f}%)]\t"
            f"C-index: {running_c:.6f}\t"
            f"Time: {elapsed:.1f}s",
            end="" if batch_idx + 1 < len(loader) else "\n",
        )

    c_index = harrell_c_index(times, events, risks) if len(times) >= 2 else 0.0

    # Cox risk sets must span the evaluation cohort, not individual B=1 cases.
    cohort_loss, _ = cox_loss_fn(
        {"risk_pred": torch.tensor(risks, dtype=torch.float32)},
        {
            "os_months": torch.tensor(times, dtype=torch.float32),
            "death": torch.tensor(events, dtype=torch.float32),
            "has_survival": torch.ones(len(times)),
        },
    )
    loss_list = [float(cohort_loss)]

    metrics: Dict[str, float] = {
        "loss_cox": float(np.mean(loss_list)) if loss_list else 0.0,
        "c_index": c_index,
        "surv_n": float(len(times)),
        "event_n": float(np.sum(events)) if events else 0.0,
        "dice_wt": float(np.mean(dice_wt_list)) if dice_wt_list else 0.0,
        "dice_tc": float(np.mean(dice_tc_list)) if dice_tc_list else 0.0,
        "mean_dice": float(np.mean(mean_dice_list)) if mean_dice_list else 0.0,
        "std_dice": float(np.std(mean_dice_list)) if mean_dice_list else 0.0,
    }

    if dataset in {"BraTS", "UCSF"}:
        metrics["dice_et"] = float(np.mean(dice_et_list)) if dice_et_list else 0.0

        print(
            f"{split_name} | "
            f"C-index={metrics['c_index']:.6f} | "
            f"surv/event={int(metrics['surv_n'])}/"
            f"{int(metrics['event_n'])} | "
            f"WT={metrics['dice_wt']:.6f} | "
            f"TC={metrics['dice_tc']:.6f} | "
            f"ET={metrics['dice_et']:.6f} | "
            f"MeanDice={metrics['mean_dice']:.6f}"
        )
    else:
        print(
            f"{split_name} | "
            f"C-index={metrics['c_index']:.6f} | "
            f"surv/event={int(metrics['surv_n'])}/"
            f"{int(metrics['event_n'])} | "
            f"WT={metrics['dice_wt']:.6f} | "
            f"TC={metrics['dice_tc']:.6f} | "
            f"MeanDice={metrics['mean_dice']:.6f}"
        )

    print("========================================")
    return metrics


# =========================================================
# 6. Segmentation checkpoint resolver
# =========================================================
def resolve_seg_checkpoint(args):
    if args.seg_checkpoint:
        path = Path(args.seg_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    directory = Path(args.seg_checkpoint_dir)
    names = [
        f"{args.model}_{args.dataset}_Seg_best.pt",
        f"{args.model}_{args.dataset}_best.pt",
    ]
    for name in names:
        direct = directory / name
        if direct.is_file():
            return str(direct)
    matches = sorted({p for name in names for p in directory.rglob(name)})
    if len(matches) == 1:
        return str(matches[0])
    raise FileNotFoundError(
        f"Expected one {args.dataset}/{args.model} checkpoint under {directory}; "
        f"found {matches}. Set --seg-checkpoint explicitly."
    )


# =========================================================
# 7. Dataloader / model / optimizer
# =========================================================
def build_dataloaders(args):
    defaults = {
        "BraTS": "BraTS_survival_split.csv",
        "UCSF": "UCSF-PDGM_survival_all_split.csv",
        "ZZU": "ZZU_split.csv",
    }
    split = (
        Path(args.split_csv)
        if args.split_csv
        else PROJECT_ROOT / "splits" / defaults[args.dataset]
    )
    if not split.is_file():
        raise FileNotFoundError(
            f"Segmentation split required; never recreate it for prognosis: {split}"
        )
    frame = pd.read_csv(split)
    if not {"case_id", "split"}.issubset(frame.columns):
        raise ValueError("Split must contain case_id and split columns.")
    frame["case_id"] = frame["case_id"].astype(str).str.strip()
    frame["split"] = (
        frame["split"].astype(str).str.lower().str.strip().replace({"val": "valid"})
    )
    if (
        frame.case_id.duplicated().any()
        or not frame["split"].isin(["train", "valid", "test"]).all()
    ):
        raise ValueError(
            "Duplicate patient IDs or invalid group in segmentation split."
        )
    common = dict(
        root=args.root,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        num_workers=args.num_workers,
        pin_memory=not args.no_pin_memory,
        foreground_prob=args.foreground_prob,
        augment=not args.no_augment,
        split_csv_path=str(split),
        load_existing_split=True,
    )
    if args.dataset == "BraTS":
        loaders = dataloaders_brats.get_dataloaders(
            **common, survival_csv=args.survival_csv or None
        )
    elif args.dataset == "UCSF":
        loaders = dataloaders_ucsf_pdgm.get_dataloaders(
            **common,
            metadata_csv=args.ucsf_metadata_csv or None,
            exclude_brats_overlap=False,
            exclude_followup=True,
        )
    else:
        loaders = dataloaders_zzu.get_dataloaders(
            **common, clinical_excel=args.clinical_excel, sheet_name=args.sheet_name
        )
        loaders[1].dataset.patch_size = None
        loaders[2].dataset.patch_size = None
    # Every patient and group must match the segmentation split exactly.
    for group, loader in zip(("train", "valid", "test"), loaders):
        expected = set(frame.loc[frame["split"] == group, "case_id"])
        actual = {str(c["case_id"]) for c in loader.dataset.cases}
        if not expected or expected != actual or len(actual) != len(loader.dataset):
            raise ValueError(
                f"{group} does not exactly match segmentation split; "
                f"missing={sorted(expected-actual)[:10]}, extra={sorted(actual-expected)[:10]}"
            )
        loader.survival_inference = dict(
            roi_size=args.patch_size,
            overlap=args.sw_overlap,
            sw_batch_size=args.sw_batch_size,
        )
        selection = selection_from_args(args)
        base_collate = loader.collate_fn
        if isinstance(base_collate, ClinicalSelectionCollator):
            base_collate = base_collate.base_collate
        loader.collate_fn = ClinicalSelectionCollator(selection, base_collate)
        loader.clinical_selection = selection.to_dict()
    args.split_sha256 = hashlib.sha256(split.read_bytes()).hexdigest()
    args.split_csv = str(split.resolve())
    print(f"Fixed split: {split} | SHA256: {args.split_sha256}")
    print("Train / Valid / Test:", [len(l.dataset) for l in loaders])
    return loaders[0], loaders[1], loaders[2], None, str(split)


def build(args: argparse.Namespace):
    selection = configure_clinical_args(args)
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    print(f"Using device: {device}")

    (
        train_loader,
        val_loader,
        test_loader,
        brats_survival_table,
        split_csv_path,
    ) = build_dataloaders(args)

    seg_checkpoint = resolve_seg_checkpoint(args)

    expected_num_classes = 3 if args.dataset == "ZZU" else 4

    if args.num_classes is None:
        args.num_classes = expected_num_classes

    if args.num_classes != expected_num_classes:
        raise ValueError(
            f"{args.dataset} requires num_classes="
            f"{expected_num_classes}, got {args.num_classes}"
        )

    model = SegSurvSPOAModel(
        backbone_name=args.model,
        in_channels=args.in_channels,
        num_classes=args.num_classes,
        base_channels=args.base_channels,
        token_dim=args.token_dim,
        clinical_dim=args.clinical_dim,
        dropout=args.dropout,
        deep_supervision=args.deep_supervision,
        freeze_backbone=False,
        # For finetune/SPOA survival loss must be able to reach the backbone.
        detach_backbone_features=False,
        detach_seg_for_dith=args.detach_seg_for_dith,
        use_gt_dith_mask=args.use_gt_dith_mask,
        dith_num_prototypes=args.dith_num_prototypes,
        dith_grid_size=args.dith_grid_size,
        gca_heads=args.gca_heads,
        gca_depth=args.gca_depth,
        pretrained_backbone=seg_checkpoint,
        load_seg_head=args.load_seg_head,
    ).to(device)

    attach_selection(model, selection)
    verify_segmentation_checkpoint(model, args, seg_checkpoint)

    configure_training_strategy(model, args.strategy)

    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"Using DataParallel with " f"{torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    cox_loss_fn = CoxPrognosisLoss().to(device)

    lambda_seg = effective_lambda_seg(args)
    seg_loss_fn: Optional[nn.Module] = None

    if lambda_seg > 0:
        seg_loss_fn = SegmentationLoss(
            num_classes=args.num_classes,
            dice_weight=args.dice_weight,
            ce_weight=args.ce_weight,
            include_background=args.include_background,
            class_weights=args.class_weights,
        ).to(device)

    real_model = unwrap_model(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    if (
        args.backbone_lr is not None
        and args.backbone_lr > 0
        and args.strategy != "freeze"
    ):
        backbone_params = []
        new_params = []

        for name, p in real_model.named_parameters():
            if not p.requires_grad:
                continue

            if name.startswith("backbone."):
                backbone_params.append(p)
            else:
                new_params.append(p)

        param_groups = []

        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": args.backbone_lr})
        if new_params:
            param_groups.append({"params": new_params, "lr": args.lr})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        print(
            "[Optimizer] differential LR | "
            f"backbone={args.backbone_lr} | "
            f"new={args.lr}"
        )
    else:
        optimizer = torch.optim.AdamW(
            trainable_params, lr=args.lr, weight_decay=args.weight_decay
        )

    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=args.plateau_factor,
            patience=args.plateau_patience,
            min_lr=args.min_lr,
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )
    elif args.scheduler == "none":
        scheduler = None
    else:
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")

    print(f"Strategy:       {args.strategy}")
    print(f"Seg checkpoint: {seg_checkpoint}")
    print(f"Num classes:    {args.num_classes}")
    print(f"Clinical dim:   {args.clinical_dim}")
    print(
        f"Clinical groups: {list(selection.groups) if selection.groups else 'none (clinical branch removed)'}"
    )
    print(f"Clinical columns: {list(selection.columns)}")
    print(f"Clinical schema SHA256: {selection.schema_hash}")
    print(f"lambda_cox:     {args.lambda_cox}")
    print(f"lambda_seg:     {lambda_seg}")
    if args.strategy == "spoa":
        print(f"SPOA grad rho:  {args.spoa_grad_rho}")
    print(f"Trainable parameters: " f"{sum(p.numel() for p in trainable_params):,}")
    print(f"Total parameters:     " f"{sum(p.numel() for p in model.parameters()):,}")

    return (
        device,
        train_loader,
        val_loader,
        test_loader,
        brats_survival_table,
        model,
        cox_loss_fn,
        seg_loss_fn,
        optimizer,
        scheduler,
        lambda_seg,
        split_csv_path,
    )


# =========================================================
# 8. Checkpoint / CSV
# =========================================================
def save_checkpoint(
    save_path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
    best_score: float,
    args: argparse.Namespace,
) -> None:
    checkpoint = {
        "epoch": int(epoch),
        "model_state_dict": unwrap_model(model).state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "best_score": float(best_score),
        "args": vars(args),
        "clinical_selection": args.clinical_selection,
    }

    torch.save(checkpoint, str(save_path))


def load_checkpoint(
    resume_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    device: torch.device,
) -> Tuple[int, Optional[float]]:
    checkpoint = torch.load(resume_path, map_location=device)

    check_checkpoint_selection(checkpoint, unwrap_model(model))

    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_score = checkpoint.get("best_score")

    if best_score is not None:
        best_score = float(best_score)

    print(f"Resume from: {resume_path}")
    print(f"Start epoch: {start_epoch}")
    print(f"Previous best C-index: {best_score}")

    return start_epoch, best_score


def load_model_weights_only(
    checkpoint_path: Path, model: nn.Module, device: torch.device
) -> None:
    checkpoint = torch.load(str(checkpoint_path), map_location=device)

    check_checkpoint_selection(checkpoint, unwrap_model(model))

    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"], strict=True)

    print(f"[Best checkpoint loaded] " f"{checkpoint_path}")


def log_contains_epoch(log_path: Path, epoch: int) -> bool:
    """Return True if the CSV log already contains the requested epoch."""
    if not log_path.is_file():
        return False

    try:
        df = pd.read_csv(log_path, usecols=["epoch"])
    except Exception:
        return False

    epochs = pd.to_numeric(df["epoch"], errors="coerce")
    return bool((epochs == int(epoch)).any())


# =========================================================
# 9. Case-level risk prediction export
# =========================================================
@torch.no_grad()
def export_case_predictions(
    model: nn.Module,
    device: torch.device,
    loader: torch.utils.data.DataLoader,
    dataset: str,
    model_name: str,
    strategy: str,
    split_name: str,
    brats_survival_table: Optional[BraTSSurvivalClinicalTable],
    save_path: Path,
    use_amp: bool = False,
) -> pd.DataFrame:
    model.eval()
    loader = deterministic_export_loader(loader)

    rows: List[Dict[str, Any]] = []

    for data, target in loader:
        data = data.cpu()
        target = move_target_to_device(target, torch.device("cpu"))

        if not isinstance(target, dict):
            raise TypeError("Prediction export requires dict target.")

        target = ensure_survival_target(
            target=target,
            dataset=dataset,
            device=torch.device("cpu"),
            brats_survival_table=brats_survival_table,
        )

        case_ids = get_case_ids(target)

        outputs = predict_full_case(model, data, target, device, loader, use_amp)

        risks = outputs["risk_pred"].detach().float().view(-1).cpu().numpy()
        os_months = target["os_months"].detach().float().view(-1).cpu().numpy()
        deaths = target["death"].detach().float().view(-1).cpu().numpy()
        valid = target["has_survival"].detach().float().view(-1).cpu().numpy()

        if len(case_ids) != len(risks):
            raise RuntimeError(
                f"case_id count ({len(case_ids)}) != " f"risk count ({len(risks)})"
            )

        for cid, risk, os_m, death, hv in zip(
            case_ids, risks, os_months, deaths, valid
        ):
            if hv <= 0.5 or os_m <= 0:
                continue

            rows.append(
                {
                    "case_id": str(cid),
                    "dataset": dataset,
                    "model": model_name,
                    "strategy": strategy,
                    "split": split_name,
                    "os_months": float(os_m),
                    "death": int(death),
                    "risk_score": float(risk),
                }
            )

    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError(f"No valid predictions generated for {split_name}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False, encoding="utf-8-sig")

    c_index = harrell_c_index(
        df["os_months"].to_numpy(), df["death"].to_numpy(), df["risk_score"].to_numpy()
    )

    print(
        f"[Predictions] {split_name}: "
        f"n={len(df)}, C-index={c_index:.6f} -> {save_path}"
    )

    return df


# =========================================================
# 10. Main train
# =========================================================
def train(args: argparse.Namespace) -> None:
    selection = configure_clinical_args(args)
    save_dir = Path(args.save_dir)
    # Full-schema defaults retain old paths; reduced schemas have separate namespaces.
    if not selection.is_all:
        save_dir = save_dir / selection.tag
    exp_name = args.experiment_name
    if not selection.is_all:
        exp_name = f"{exp_name}_{selection.tag}"
    best_path = save_dir / f"{args.model}_{args.dataset}_Surv_{args.strategy}_best.pt"
    last_path = save_dir / f"{args.model}_{args.dataset}_Surv_{args.strategy}_last.pt"
    log_path = save_dir / f"{exp_name}_log.csv"
    if not args.resume and any(
        path.exists() for path in (best_path, last_path, log_path)
    ):
        raise FileExistsError(
            "Results already exist for this clinical schema. Use a new --save-dir "
            "or --resume; existing checkpoints are not overwritten by a fresh ablation."
        )
    set_seed(args.seed, deterministic=not args.fast)

    (
        device,
        train_loader,
        val_loader,
        test_loader,
        brats_survival_table,
        model,
        cox_loss_fn,
        seg_loss_fn,
        optimizer,
        scheduler,
        lambda_seg,
        split_csv_path,
    ) = build(args)

    save_dir.mkdir(parents=True, exist_ok=True)

    (save_dir / f"{exp_name}_clinical_config.json").write_text(
        json.dumps(args.clinical_selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    start_epoch = 1
    best_score: Optional[float] = None

    if args.resume:
        start_epoch, best_score = load_checkpoint(
            resume_path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    # -----------------------------------------------------
    # Epoch 0: baseline BEFORE any survival adaptation
    # -----------------------------------------------------
    # This evaluates the model immediately after loading the
    # segmentation checkpoint and configuring the selected
    # training strategy, but BEFORE the first optimizer step.
    #
    # WT/TC Dice are the true segmentation-preservation baseline.
    # C-index is also computed for completeness, but the survival
    # head has not been trained yet, so Epoch-0 C-index should NOT
    # be used for model selection or scientific comparison.
    if start_epoch == 1:
        print("\n" + "=" * 72)
        print("[Epoch 0] Baseline evaluation BEFORE survival training")
        print(
            f"Dataset={args.dataset} | "
            f"Model={args.model} | "
            f"Strategy={args.strategy}"
        )
        print("=" * 72)

        epoch0_metrics = validate(
            model=model,
            device=device,
            loader=val_loader,
            cox_loss_fn=cox_loss_fn,
            dataset=args.dataset,
            brats_survival_table=brats_survival_table,
            epoch=0,
            split_name="Val0",
            use_amp=use_amp,
        )

        print(
            f"[Epoch 0 Summary] "
            f"WT={epoch0_metrics['dice_wt']:.6f} | "
            f"TC={epoch0_metrics['dice_tc']:.6f} | "
            f"MeanDice={epoch0_metrics['mean_dice']:.6f} | "
            f"C-index={epoch0_metrics['c_index']:.6f} "
            f"(reference only; survival head is untrained)"
        )
        if args.dataset in {"BraTS", "UCSF"}:
            print(f"[Epoch 0 Summary] " f"ET={epoch0_metrics['dice_et']:.6f}")
        print("=" * 72)

        # Save Epoch 0 to the SAME CSV so later analysis can directly
        # compute Dice drop / retention relative to the pretrained
        # segmentation checkpoint. It does NOT affect best_score.
        if not log_contains_epoch(log_path, 0):
            epoch0_lr = float(optimizer.param_groups[0]["lr"])

            epoch0_row: Dict[str, Any] = {
                "epoch": 0,
                "dataset": args.dataset,
                "model": args.model,
                "strategy": args.strategy,
                "lr": epoch0_lr,
                "train_loss": np.nan,
                "train_loss_cox": np.nan,
                "train_loss_seg": np.nan,
                "train_cox_valid_n": np.nan,
                "train_cox_event_n": np.nan,
                "val_c_index": epoch0_metrics["c_index"],
                "val_loss_cox": epoch0_metrics["loss_cox"],
                "val_surv_n": epoch0_metrics["surv_n"],
                "val_event_n": epoch0_metrics["event_n"],
                "val_dice_wt": epoch0_metrics["dice_wt"],
                "val_dice_tc": epoch0_metrics["dice_tc"],
                "val_mean_dice": epoch0_metrics["mean_dice"],
                "val_std_dice": epoch0_metrics["std_dice"],
            }

            if args.dataset in {"BraTS", "UCSF"}:
                epoch0_row["val_dice_et"] = epoch0_metrics["dice_et"]

            append_log_csv(log_path, epoch0_row)
            print(f"[Epoch 0 Log] Saved to: {log_path}")
        else:
            print(
                f"[Epoch 0 Log] epoch=0 already exists in {log_path}; "
                f"skip duplicate row."
            )

    for epoch in range(start_epoch, args.epochs + 1):
        try:
            train_metrics = train_one_epoch(
                model=model,
                device=device,
                train_loader=train_loader,
                optimizer=optimizer,
                cox_loss_fn=cox_loss_fn,
                seg_loss_fn=seg_loss_fn,
                dataset=args.dataset,
                brats_survival_table=brats_survival_table,
                epoch=epoch,
                lambda_cox=args.lambda_cox,
                lambda_seg=lambda_seg,
                strategy=args.strategy,
                spoa_grad_rho=args.spoa_grad_rho,
                use_gt_dith_mask=args.use_gt_dith_mask,
                use_amp=use_amp,
                scaler=scaler,
                grad_clip=args.grad_clip,
            )

            val_metrics = validate(
                model=model,
                device=device,
                loader=val_loader,
                cox_loss_fn=cox_loss_fn,
                dataset=args.dataset,
                brats_survival_table=brats_survival_table,
                epoch=epoch,
                split_name="Val",
                use_amp=use_amp,
            )

        except KeyboardInterrupt:
            print("Training interrupted by user.")
            sys.exit(0)

        current_score = float(val_metrics["c_index"])

        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(current_score)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])

        row: Dict[str, Any] = {
            "epoch": epoch,
            "dataset": args.dataset,
            "model": args.model,
            "strategy": args.strategy,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_loss_cox": train_metrics["loss_cox"],
            "train_loss_seg": train_metrics["loss_seg"],
            "train_cox_valid_n": train_metrics["cox_valid_n"],
            "train_cox_event_n": train_metrics["cox_event_n"],
            "val_c_index": val_metrics["c_index"],
            "val_loss_cox": val_metrics["loss_cox"],
            "val_surv_n": val_metrics["surv_n"],
            "val_event_n": val_metrics["event_n"],
            "val_dice_wt": val_metrics["dice_wt"],
            "val_dice_tc": val_metrics["dice_tc"],
            "val_mean_dice": val_metrics["mean_dice"],
            "val_std_dice": val_metrics["std_dice"],
        }

        if args.dataset in {"BraTS", "UCSF"}:
            row["val_dice_et"] = val_metrics["dice_et"]

        append_log_csv(log_path, row)

        save_checkpoint(
            save_path=last_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            best_score=(best_score if best_score is not None else current_score),
            args=args,
        )

        if best_score is None or current_score > best_score:
            print(f"Saving best model: " f"{best_score} -> {current_score:.6f}")
            best_score = current_score

            save_checkpoint(
                save_path=best_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                best_score=best_score,
                args=args,
            )
        else:
            print(
                f"Not saving best. "
                f"Current C-index={current_score:.6f}, "
                f"Best={best_score:.6f}"
            )

        print(
            f"Epoch {epoch} finished | "
            f"strategy={args.strategy} | "
            f"val_C={val_metrics['c_index']:.6f} | "
            f"WT={val_metrics['dice_wt']:.6f} | "
            f"TC={val_metrics['dice_tc']:.6f} | "
            f"best={best_score:.6f} | "
            f"lr={current_lr:.8f}"
        )

    # -----------------------------------------------------
    # Final evaluation must use BEST validation-C-index model
    # -----------------------------------------------------
    if not best_path.is_file():
        raise FileNotFoundError(f"Best checkpoint was not created: {best_path}")

    load_model_weights_only(best_path, model, device)

    print("\n[Final Test using BEST checkpoint]")
    test_metrics = validate(
        model=model,
        device=device,
        loader=test_loader,
        cox_loss_fn=cox_loss_fn,
        dataset=args.dataset,
        brats_survival_table=brats_survival_table,
        epoch=args.epochs,
        split_name="Test",
        use_amp=use_amp,
    )

    # -----------------------------------------------------
    # Export case-level risk score for downstream analysis
    # -----------------------------------------------------
    prediction_dir = (
        Path(args.prediction_dir) if args.prediction_dir else save_dir / "predictions"
    )

    # Reset random state before export. This makes train-set random crops
    # reproducible for a fixed seed if the training dataset itself uses them.
    set_seed(args.seed, deterministic=True)

    pred_train = export_case_predictions(
        model=model,
        device=device,
        loader=train_loader,
        dataset=args.dataset,
        model_name=args.model,
        strategy=args.strategy,
        split_name="train",
        brats_survival_table=brats_survival_table,
        save_path=(prediction_dir / f"{exp_name}_train_predictions.csv"),
        use_amp=use_amp,
    )

    pred_val = export_case_predictions(
        model=model,
        device=device,
        loader=val_loader,
        dataset=args.dataset,
        model_name=args.model,
        strategy=args.strategy,
        split_name="valid",
        brats_survival_table=brats_survival_table,
        save_path=(prediction_dir / f"{exp_name}_valid_predictions.csv"),
        use_amp=use_amp,
    )

    pred_test = export_case_predictions(
        model=model,
        device=device,
        loader=test_loader,
        dataset=args.dataset,
        model_name=args.model,
        strategy=args.strategy,
        split_name="test",
        brats_survival_table=brats_survival_table,
        save_path=(prediction_dir / f"{exp_name}_test_predictions.csv"),
        use_amp=use_amp,
    )

    run_summary = {
        "dataset": args.dataset,
        "model": args.model,
        "strategy": args.strategy,
        "experiment_name": exp_name,
        "clinical_selection": args.clinical_selection,
        "split_csv": split_csv_path,
        "split_sha256": args.split_sha256,
        "risk_aggregation": "mean_window_log_risk",
        "best_checkpoint": str(best_path),
        "best_val_c_index": float(best_score),
        "final_test_c_index": float(test_metrics["c_index"]),
        "prediction_files": {
            "train": str(prediction_dir / f"{exp_name}_train_predictions.csv"),
            "valid": str(prediction_dir / f"{exp_name}_valid_predictions.csv"),
            "test": str(prediction_dir / f"{exp_name}_test_predictions.csv"),
        },
        "prediction_n": {
            "train": int(len(pred_train)),
            "valid": int(len(pred_val)),
            "test": int(len(pred_test)),
        },
    }

    summary_path = save_dir / f"{exp_name}_summary.json"
    summary_path.write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[Run summary] {summary_path}")


# =========================================================
# 11. Args
# =========================================================
def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "BraTS / UCSF / ZZU survival training with "
            "freeze, finetune, or model-level SPOA"
        )
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        type=parse_dataset,
        choices=["BraTS", "UCSF", "ZZU"],
        default="UCSF",
    )
    parser.add_argument("--data-root", type=str, dest="root", default="")
    parser.add_argument(
        "--clinical-excel",
        type=str,
        default=str(PROJECT_ROOT / "zzu.xlsx"),
        help="ZZU clinical Excel; BraTS does not use it",
    )
    parser.add_argument("--sheet-name", type=str, default="Sheet1")
    parser.add_argument(
        "--survival-csv",
        type=str,
        default="",
        help="BraTS survival_info.csv; empty -> auto path",
    )
    parser.add_argument(
        "--split-csv",
        type=str,
        default="",
        help="Empty -> ./splits/{dataset}_split.csv",
    )
    parser.add_argument(
        "--only-survival-labeled",
        action="store_true",
        default=True,
        help="BraTS stage-2 uses survival-labeled cases when supported by dataloader",
    )
    parser.add_argument(
        "--no-only-survival-labeled", dest="only_survival_labeled", action="store_false"
    )
    parser.add_argument("--patch-size", type=parse_patch_size, default=[64, 64, 64])
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--foreground-prob", type=float, default=0.8)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pin-memory", action="store_true")

    # Backbone / model
    parser.add_argument(
        "--model",
        type=str,
        default="nnunet",
        choices=[
            "nnunet",
            "segresnet",
            "transbts",
            "swin_unetr",
            "mednext",
            "sam_med3d",
        ],
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="finetune",
        choices=["freeze", "finetune", "spoa"],
        help=(
            "freeze=freeze segmentation backbone; "
            "finetune=fully open backbone without SPOA residual; "
            "spoa=fully open backbone + orthogonal adapter + seg preservation loss + backbone gradient orthogonal projection"
        ),
    )
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--token-dim", type=int, default=128)
    parser.add_argument(
        "--clinical-dim",
        type=int,
        default=None,
        help="Derived from selected encoded columns; explicit value must match",
    )
    parser.add_argument(
        "--clinical-features",
        nargs="+",
        default=None,
        help="Active dataset groups, comma/space separated; all/none/auto. "
        "Overrides the dataset option; input dimension is derived automatically.",
    )
    parser.add_argument(
        "--brats-clinical-features",
        nargs="+",
        default=["all"],
        help="BraTS defaults: age,eor (EOR expands to 3 columns)",
    )
    parser.add_argument(
        "--ucsf-clinical-features",
        nargs="+",
        default=["age,sex,grade,diagnosis,mgmt,mgmt_index,idh"],
        help="UCSF defaults: age,sex,grade,diagnosis,mgmt,mgmt_index,idh,1p19q,eor",
    )
    parser.add_argument(
        "--zzu-clinical-features",
        nargs="+",
        default=["all"],
        help="ZZU defaults: sex,age,kps,resection,radiotherapy,chemotherapy,ki67,who2021",
    )
    parser.add_argument(
        "--list-clinical-features",
        action="store_true",
        help="Print all three group/encoded-column schemas and exit",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--deep-supervision", action="store_true")
    parser.add_argument("--detach-seg-for-dith", action="store_true", default=True)
    parser.add_argument(
        "--no-detach-seg-for-dith", dest="detach_seg_for_dith", action="store_false"
    )
    parser.add_argument("--use-gt-dith-mask", action="store_true")
    parser.add_argument("--dith-num-prototypes", type=int, default=4)
    parser.add_argument("--dith-grid-size", type=int, default=16)
    parser.add_argument("--gca-heads", type=int, default=4)
    parser.add_argument("--gca-depth", type=int, default=1)

    # Segmentation checkpoint
    parser.add_argument(
        "--seg-checkpoint",
        type=str,
        default="",
        help="Manual segmentation checkpoint; empty -> auto resolve",
    )
    parser.add_argument(
        "--seg-checkpoint-dir", type=str, default=str(PROJECT_ROOT / "Trained_models")
    )
    parser.add_argument(
        "--load-seg-head", dest="load_seg_head", action="store_true", default=True
    )
    parser.add_argument(
        "--no-load-seg-head", dest="load_seg_head", action="store_false"
    )

    # Loss
    parser.add_argument("--lambda-cox", type=float, default=1)
    parser.add_argument(
        "--lambda-seg", type=float, default=0.1, help="Used only by strategy=spoa"
    )
    parser.add_argument(
        "--spoa-grad-rho",
        type=float,
        default=1.0,
        help=(
            "Magnitude cap for projected Cox gradient on the backbone. "
            "rho=1.0 enforces ||g_cox_perp_used|| <= ||g_seg||; "
            "rho<=0 disables only the magnitude cap."
        ),
    )
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--include-background", action="store_true")
    parser.add_argument("--class-weights", type=float, nargs="+", default=None)

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4, dest="lr")
    parser.add_argument(
        "--backbone-lr",
        type=float,
        default=None,
        help="Optional differential LR for unfrozen backbone",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--multi-gpu", action="store_true")

    # Scheduler
    parser.add_argument(
        "--scheduler",
        type=str,
        default="plateau",
        choices=["plateau", "cosine", "none"],
    )
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-patience", type=int, default=8)

    # Saving
    parser.add_argument(
        "--save-dir",
        type=str,
        default=str(PROJECT_ROOT / "Trained_models" / "survival_fullvolume"),
    )
    parser.add_argument("--prediction-dir", type=str, default="")
    parser.add_argument("--experiment-name", type=str, default="auto")
    parser.add_argument("--resume", type=str, default="")

    parser.add_argument("--ucsf-metadata-csv", default="")
    parser.add_argument("--sw-overlap", type=float, default=0.5)
    parser.add_argument("--sw-batch-size", type=int, default=1)
    args = parser.parse_args()
    if len(args.patch_size) != 3 or min(args.patch_size) <= 0:
        parser.error("--patch-size requires three positive dimensions.")
    if min(args.train_ratio, args.val_ratio, args.test_ratio) <= 0:
        parser.error("Train/validation/test ratios must all be positive.")

    if args.list_clinical_features:
        print(json.dumps(clinical_catalog(), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    if not args.root:
        roots = {
            "BraTS": str(PROJECT_ROOT / "datasets" / "BraTS2020"),
            "UCSF": str(PROJECT_ROOT / "datasets" / "UCSF-PDGM-v3"),
        }
        if args.dataset == "ZZU":
            parser.error("ZZU requires --data-root with the original image directory.")
        args.root = roots[args.dataset]
    if not args.only_survival_labeled:
        parser.error("Prognosis requires the survival-eligible segmentation cohort.")
    if not 0 <= args.sw_overlap < 1 or args.sw_batch_size < 1:
        parser.error("Invalid sliding-window overlap/batch size.")
    if args.batch_size < 2:
        parser.error("Cox training requires --batch-size >= 2.")
    if args.use_gt_dith_mask:
        parser.error("GT DITH masks are disabled: evaluation must use predicted masks.")

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        parser.error("--train-ratio + --val-ratio + " "--test-ratio must equal 1")

    expected_num_classes = 3 if args.dataset == "ZZU" else 4

    if args.num_classes is None:
        args.num_classes = expected_num_classes

    if args.num_classes != expected_num_classes:
        parser.error(f"{args.dataset} requires {expected_num_classes} classes.")

    try:
        configure_clinical_args(args)
    except ValueError as e:
        parser.error(str(e))

    if args.class_weights is not None and len(args.class_weights) != args.num_classes:
        parser.error("--class-weights count must equal --num-classes")

    if args.dataset == "ZZU" and not args.clinical_excel:
        parser.error("ZZU requires --clinical-excel")

    if args.experiment_name == "auto":
        args.experiment_name = (
            f"{args.model}_" f"{args.dataset.lower()}_" f"surv_{args.strategy}"
        )

    return args


def main() -> None:
    args = get_args()
    train(args)


if __name__ == "__main__":
    main()
