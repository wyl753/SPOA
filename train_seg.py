from __future__ import annotations

import os

# =============================================================================
# OpenMP settings
# =============================================================================
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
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

from Data import dataloaders_brats, dataloaders_ucsf_pdgm, dataloaders_zzu

from Metrics.losses import SegmentationLoss


# =============================================================================
# Project defaults
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_DATA_ROOTS = {
    "BraTS": Path(PROJECT_ROOT / "datasets" / "BraTS2020"),
    "UCSF": Path(PROJECT_ROOT / "datasets" / "UCSF-PDGM-v3"),
}

DEFAULT_SPLITS = {
    "ZZU": PROJECT_ROOT / "splits" / "ZZU_split.csv",
    "BraTS": (PROJECT_ROOT / "splits" / "BraTS_survival_split.csv"),
    "UCSF": (PROJECT_ROOT / "splits" / "UCSF-PDGM_survival_all_split.csv"),
}


# =============================================================================
# 1. Random seed
# =============================================================================


# =============================================================================
# 2. General utilities
# =============================================================================


def move_target_to_device(target: Any, device: torch.device) -> Any:
    if isinstance(target, dict):
        return {
            key: (
                value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            )
            for key, value in target.items()
        }

    if torch.is_tensor(target):
        return target.to(device, non_blocking=True)

    return target


def get_seg_target(target: Any) -> torch.Tensor:
    if isinstance(target, dict):
        if "seg" not in target:
            raise KeyError("target['seg'] is missing.")

        return target["seg"]

    if torch.is_tensor(target):
        return target

    raise TypeError(f"Unsupported target type: " f"{type(target)}")


def get_seg_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, dict):
        if "seg_logits" not in outputs:
            raise KeyError("outputs['seg_logits'] " "is missing.")

        return outputs["seg_logits"]

    if torch.is_tensor(outputs):
        return outputs

    raise TypeError(f"Unsupported output type: " f"{type(outputs)}")


# =============================================================================
# 3. Dice metrics
# =============================================================================


def prepare_seg_label(label: torch.Tensor, task: str = "BraTS") -> torch.Tensor:
    """
    BraTS 原始标签可能为 0/1/2/4，为 CE/argmax 统一将 4 -> 3。
    ZZU dataloader 已构造成 0/1/2，不做重映射。
    """
    label = label.long()
    if task in {"BraTS", "UCSF"}:
        return torch.where(label == 4, torch.full_like(label, 3), label)
    if task == "ZZU":
        return label
    raise ValueError(f"Unsupported task: {task}")


def region_dice_score(
    pred: torch.Tensor, target: torch.Tensor, task: str = "BraTS"
) -> Dict[str, float]:
    """
    BraTS:
        0=background, 1=NCR/NET, 2=ED, 3=ET
        WT = 1+2+3, TC = 1+3, ET = 3
        Mean Dice = mean(WT, TC, ET)

    ZZU:
        0=background, 1=WT excluding TC, 2=TC
        WT = 1+2, TC = 2
        Mean Dice = mean(WT, TC)
    """
    pred = prepare_seg_label(pred, task)
    target = prepare_seg_label(target, task)

    if task in {"BraTS", "UCSF"}:
        pred_wt = pred > 0
        target_wt = target > 0
        pred_tc = (pred == 1) | (pred == 3)
        target_tc = (target == 1) | (target == 3)
        pred_et = pred == 3
        target_et = target == 3

        dice_wt = binary_dice_score(pred_wt, target_wt)
        dice_tc = binary_dice_score(pred_tc, target_tc)
        dice_et = binary_dice_score(pred_et, target_et)
        mean_dice = float((dice_wt + dice_tc + dice_et) / 3.0)
        return {
            "dice_wt": dice_wt,
            "dice_tc": dice_tc,
            "dice_et": dice_et,
            "mean_dice": mean_dice,
        }

    if task == "ZZU":
        pred_wt = pred > 0
        target_wt = target > 0
        pred_tc = pred == 2
        target_tc = target == 2

        dice_wt = binary_dice_score(pred_wt, target_wt)
        dice_tc = binary_dice_score(pred_tc, target_tc)
        mean_dice = float((dice_wt + dice_tc) / 2.0)
        return {"dice_wt": dice_wt, "dice_tc": dice_tc, "mean_dice": mean_dice}

    raise ValueError(f"Unsupported task: {task}")


def class_dice_score(
    pred: torch.Tensor, target: torch.Tensor, task: str = "BraTS"
) -> Dict[str, float]:
    """类别级 Dice，仅用于观察，不作为 best checkpoint 的依据。"""
    pred = prepare_seg_label(pred, task)
    target = prepare_seg_label(target, task)

    if task in {"BraTS", "UCSF"}:
        return {
            "dice_ncr": binary_dice_score(pred == 1, target == 1),
            "dice_ed": binary_dice_score(pred == 2, target == 2),
            "dice_et_class": binary_dice_score(pred == 3, target == 3),
        }

    if task == "ZZU":
        return {
            "dice_wt_excl_tc": binary_dice_score(pred == 1, target == 1),
            "dice_tc_class": binary_dice_score(pred == 2, target == 2),
        }

    raise ValueError(f"Unsupported task: {task}")


# =============================================================================
# 4. Train / validation
# =============================================================================
def train_one_epoch(
    model: nn.Module,
    device: torch.device,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epoch: int,
    use_amp: bool,
    scaler: Optional[torch.cuda.amp.GradScaler],
    grad_clip: float,
) -> Dict[str, float]:
    model.train()
    t0 = time.time()

    loss_list: List[float] = []
    seg_loss_list: List[float] = []
    dice_loss_list: List[float] = []
    ce_loss_list: List[float] = []

    for batch_idx, (data, target) in enumerate(train_loader):
        data = data.to(device, non_blocking=True)
        target = move_target_to_device(target, device)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            outputs = model(data)

            loss, loss_dict = criterion(outputs, target)

        if use_amp:
            assert scaler is not None

            scaler.scale(loss).backward()

            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

        else:
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()

        loss_list.append(tensor_to_float(loss))
        seg_loss_list.append(tensor_to_float(loss_dict.get("loss_seg", loss)))
        dice_loss_list.append(tensor_to_float(loss_dict.get("loss_dice", 0.0)))
        ce_loss_list.append(tensor_to_float(loss_dict.get("loss_ce", 0.0)))

        elapsed = time.time() - t0

        progress = 100.0 * (batch_idx + 1) / max(1, len(train_loader))

        if batch_idx + 1 < len(train_loader):
            print(
                "\rTrain Epoch: {} "
                "[{}/{} ({:.1f}%)]\t"
                "Loss: {:.6f}\t"
                "DiceLoss: {:.6f}\t"
                "CELoss: {:.6f}\t"
                "Time: {:.1f}s".format(
                    epoch,
                    batch_idx + 1,
                    len(train_loader),
                    progress,
                    loss_list[-1],
                    dice_loss_list[-1],
                    ce_loss_list[-1],
                    elapsed,
                ),
                end="",
            )
        else:
            print(
                "\rTrain Epoch: {} "
                "[{}/{} ({:.1f}%)]\t"
                "Avg Loss: {:.6f}\t"
                "Seg: {:.6f}\t"
                "DiceLoss: {:.6f}\t"
                "CELoss: {:.6f}\t"
                "Time: {:.1f}s".format(
                    epoch,
                    batch_idx + 1,
                    len(train_loader),
                    progress,
                    float(np.mean(loss_list)),
                    float(np.mean(seg_loss_list)),
                    float(np.mean(dice_loss_list)),
                    float(np.mean(ce_loss_list)),
                    elapsed,
                )
            )

    return {
        "loss": (float(np.mean(loss_list)) if loss_list else 0.0),
        "loss_seg": (float(np.mean(seg_loss_list)) if seg_loss_list else 0.0),
        "loss_dice": (float(np.mean(dice_loss_list)) if dice_loss_list else 0.0),
        "loss_ce": (float(np.mean(ce_loss_list)) if ce_loss_list else 0.0),
    }


@torch.no_grad()
def validate(
    model,
    device,
    loader,
    criterion,
    epoch_label,
    use_amp,
    roi_size=(64, 64, 64),
    overlap=0.5,
    sw_batch_size=1,
    dataset="BraTS",
):
    model.eval()
    eval_criterion = copy.deepcopy(criterion).cpu() if criterion is not None else None
    losses, region_rows, class_rows = [], [], []
    for index, (data, target) in enumerate(loader):
        seg = prepare_seg_label(get_seg_target(target).cpu(), dataset)
        logits = sliding_window_logits(
            model,
            data,
            device,
            roi_size=roi_size,
            overlap=overlap,
            sw_batch_size=sw_batch_size,
            use_amp=use_amp,
        )
        if eval_criterion is not None:
            loss, _ = eval_criterion({"seg_logits": logits}, {"seg": seg})
            losses.append(tensor_to_float(loss))
        pred = logits.argmax(dim=1)
        region_rows.append(region_dice_score(pred, seg, dataset))
        class_rows.append(class_dice_score(pred, seg, dataset))
        print(
            f"{epoch_label}: [{index+1}/{len(loader)}] Mean Dice: "
            f"{np.mean([r['mean_dice'] for r in region_rows]):.6f}"
        )
    if not region_rows:
        raise ValueError("Validation/test loader must not be empty.")
    metrics = {
        key: float(np.mean([r[key] for r in region_rows])) for key in region_rows[0]
    }
    metrics.update(
        {key: float(np.mean([r[key] for r in class_rows])) for key in class_rows[0]}
    )
    metrics["val_loss"] = float(np.mean(losses)) if losses else 0.0
    metrics["std_dice"] = float(np.std([r["mean_dice"] for r in region_rows]))
    print(
        "Segmentation Dice | " + " | ".join(f"{k}={v:.6f}" for k, v in metrics.items())
    )
    return metrics


# =============================================================================
# 5. Model construction
# =============================================================================
def build_model(args: argparse.Namespace) -> nn.Module:
    model_name = args.model.lower()

    if model_name == "nnunet":
        from Models.nnU_Net import NNUNet3DBackbone

        return NNUNet3DBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            base_channels=(args.base_channels),
            dropout_p=args.dropout,
            deep_supervision=(args.deep_supervision),
        )

    if model_name == "segresnet":
        from Models.Segresnet import SegResNetBackbone

        return SegResNetBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            base_channels=(args.base_channels),
        )

    if model_name == "transbts":
        from Models.transbts_backbone import TransBTSBackbone

        return TransBTSBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            base_channels=(args.base_channels),
        )

    if model_name == "swin_unetr":
        from Models.swin_unetr_backbone import SwinUNETRBackbone

        return SwinUNETRBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            feature_size=(args.base_channels),
        )

    if model_name == "mednext":
        from Models.mednext_backbone import MedNeXtBackbone

        return MedNeXtBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            base_channels=(args.base_channels),
        )

    if model_name == "sam_med3d":
        from Models.sam_med3d_backbone import SAMMed3DBackbone

        return SAMMed3DBackbone(
            in_channels=(args.in_channels),
            num_classes=(args.num_classes),
            base_channels=(args.base_channels),
        )

    raise ValueError(f"Unsupported model: " f"{args.model}")


# =============================================================================
# 6. Checkpoints
# =============================================================================
def extract_state_dict(checkpoint: Any) -> Dict[str, torch.Tensor]:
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

        tensor_values = [
            value for value in checkpoint.values() if torch.is_tensor(value)
        ]

        if tensor_values:
            return checkpoint

    raise ValueError("Cannot extract state_dict " "from checkpoint.")


def strip_common_prefixes(
    state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    prefixes = ["module.", "model.", "network.", "backbone."]

    out = {}

    for key, value in state_dict.items():
        new_key = key
        changed = True

        while changed:
            changed = False

            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True

        out[new_key] = value

    return out


def load_pretrained_weights(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool,
    load_seg_head: bool,
) -> None:
    if not checkpoint_path:
        return

    p = Path(checkpoint_path)

    if not p.is_file():
        raise FileNotFoundError(f"Pretrained checkpoint " f"not found: {p}")

    real_model = unwrap_model(model)

    if hasattr(real_model, "load_pretrained_weights"):
        real_model.load_pretrained_weights(
            checkpoint_path=str(p), load_seg_head=(load_seg_head), verbose=True
        )
        return

    checkpoint = torch.load(str(p), map_location=device)

    state_dict = strip_common_prefixes(extract_state_dict(checkpoint))

    if not load_seg_head:
        filtered = {}

        for key, value in state_dict.items():
            lower = key.lower()

            if any(
                token in lower
                for token in ["seg_head", "seg_heads", "final", "classifier"]
            ):
                continue

            filtered[key] = value

        state_dict = filtered

    missing, unexpected = real_model.load_state_dict(state_dict, strict=strict)

    print(f"Loaded pretrained weights: " f"{p}")
    print(f"  missing keys:    " f"{len(missing)}")
    print(f"  unexpected keys: " f"{len(unexpected)}")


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
        "model_state_dict": (unwrap_model(model).state_dict()),
        "optimizer_state_dict": (optimizer.state_dict()),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "train_metrics": (train_metrics),
        "val_metrics": (val_metrics),
        "best_score": float(best_score),
        "args": vars(args),
    }

    torch.save(checkpoint, str(save_path))


def load_checkpoint(
    resume_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    device: torch.device,
) -> Tuple[int, Optional[float]]:
    if not resume_path:
        return 1, None

    checkpoint = torch.load(resume_path, map_location=device)

    unwrap_model(model).load_state_dict(extract_state_dict(checkpoint), strict=True)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    start_epoch = int(checkpoint.get("epoch", 0)) + 1

    best_score = checkpoint.get("best_score")

    if best_score is not None:
        best_score = float(best_score)

    print(f"Resume: {resume_path}")
    print(f"Start epoch: {start_epoch}")
    print(f"Previous best: {best_score}")

    return (start_epoch, best_score)


# =============================================================================
# 7. Build
# =============================================================================
def resolve_root(args: argparse.Namespace) -> Path:
    if args.data_root:
        return Path(args.data_root)

    if args.dataset == "ZZU":
        raise ValueError("ZZU requires --data-root pointing to its MRI case folders.")

    return DEFAULT_DATA_ROOTS[args.dataset]


def resolve_split_csv(args: argparse.Namespace) -> Path:
    if args.split_csv:
        return Path(args.split_csv)

    return DEFAULT_SPLITS[args.dataset]


def build(args: argparse.Namespace):
    device = torch.device(
        "cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu"
    )

    root = resolve_root(args)
    split_csv = resolve_split_csv(args)

    print(f"Using device: {device}")

    if args.dataset == "BraTS":
        (train_loader, val_loader, test_loader) = dataloaders_brats.get_dataloaders(
            root=root,
            survival_csv=(args.brats_survival_csv or None),
            batch_size=(args.batch_size),
            patch_size=(args.patch_size),
            train_ratio=(args.train_ratio),
            val_ratio=(args.val_ratio),
            test_ratio=(args.test_ratio),
            seed=args.seed,
            num_workers=(args.num_workers),
            pin_memory=(not args.no_pin_memory),
            foreground_prob=(args.foreground_prob),
            augment=(not args.no_augment),
            split_csv_path=(str(split_csv)),
            load_existing_split=(not args.rebuild_split),
            force_rebuild_split=(args.rebuild_split),
        )

    elif args.dataset == "ZZU":
        train_loader, val_loader, test_loader = dataloaders_zzu.get_dataloaders(
            root=root,
            clinical_excel=args.clinical_excel,
            sheet_name=args.sheet_name,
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
            split_csv_path=str(split_csv),
            load_existing_split=not args.rebuild_split,
        )
        # Existing ZZU dataset supports patch_size=None. Disable crops only for
        # segmentation evaluation; leave its shared survival API unchanged.
        val_loader.dataset.patch_size = None
        test_loader.dataset.patch_size = None

    elif args.dataset == "UCSF":
        (train_loader, val_loader, test_loader) = dataloaders_ucsf_pdgm.get_dataloaders(
            root=root,
            metadata_csv=(args.ucsf_metadata_csv or None),
            batch_size=(args.batch_size),
            patch_size=(args.patch_size),
            train_ratio=(args.train_ratio),
            val_ratio=(args.val_ratio),
            test_ratio=(args.test_ratio),
            seed=args.seed,
            num_workers=(args.num_workers),
            pin_memory=(not args.no_pin_memory),
            foreground_prob=(args.foreground_prob),
            augment=(not args.no_augment),
            split_csv_path=(str(split_csv)),
            load_existing_split=(not args.rebuild_split),
            force_rebuild_split=(args.rebuild_split),
            exclude_brats_overlap=(not args.keep_ucsf_brats_overlap),
            exclude_followup=True,
        )

    else:
        raise ValueError(f"Unsupported dataset: " f"{args.dataset}")

    print("=" * 72)
    print(f"Dataset:       " f"{args.dataset}")
    print(f"Data root:     " f"{root}")
    print(f"Split CSV:     " f"{split_csv}")
    print(f"Num classes:   " f"{args.num_classes}")
    print(f"Train cases:   " f"{len(train_loader.dataset)}")
    print(f"Valid cases:   " f"{len(val_loader.dataset)}")
    print(f"Test cases:    " f"{len(test_loader.dataset)}")
    print(f"Train batches: " f"{len(train_loader)}")
    print(f"Val batches:   " f"{len(val_loader)}")
    print("=" * 72)

    model = build_model(args)
    model.to(device)

    if args.pretrained:
        load_pretrained_weights(
            model=model,
            checkpoint_path=(args.pretrained),
            device=device,
            strict=(args.pretrained_strict),
            load_seg_head=(args.load_seg_head),
        )

    if args.multi_gpu and torch.cuda.device_count() > 1:
        print("Using DataParallel with " f"{torch.cuda.device_count()} " "GPUs")
        model = nn.DataParallel(model)

    criterion = SegmentationLoss(
        num_classes=(args.num_classes),
        dice_weight=(args.dice_weight),
        ce_weight=(args.ce_weight),
        include_background=(args.include_background),
        class_weights=(args.class_weights),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=(args.weight_decay)
    )

    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=(args.plateau_factor),
            patience=(args.plateau_patience),
            min_lr=args.min_lr,
        )

    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.min_lr
        )

    elif args.scheduler == "none":
        scheduler = None

    else:
        raise ValueError(f"Unknown scheduler: " f"{args.scheduler}")

    return (
        device,
        root,
        split_csv,
        train_loader,
        val_loader,
        test_loader,
        model,
        criterion,
        optimizer,
        scheduler,
    )


# =============================================================================
# 8. Logging
# =============================================================================


# =============================================================================
# 9. Training
# =============================================================================
def train(args: argparse.Namespace) -> None:
    set_seed(args.seed, deterministic=(not args.fast))

    (
        device,
        root,
        split_csv,
        train_loader,
        val_loader,
        test_loader,
        model,
        criterion,
        optimizer,
        scheduler,
    ) = build(args)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = save_dir / (f"{args.model}_" f"{args.dataset}_" f"Seg_best.pt")

    log_path = save_dir / (f"{args.experiment_name}" f"_log.csv")

    start_epoch = 1
    best_score: Optional[float] = None

    if args.resume:
        (start_epoch, best_score) = load_checkpoint(
            resume_path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

    use_amp = bool(args.amp and device.type == "cuda")

    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    for epoch in range(start_epoch, args.epochs + 1):
        try:
            train_metrics = train_one_epoch(
                model=model,
                device=device,
                train_loader=(train_loader),
                optimizer=optimizer,
                criterion=criterion,
                epoch=epoch,
                use_amp=use_amp,
                scaler=scaler,
                grad_clip=(args.grad_clip),
            )

            val_metrics = validate(
                model=model,
                device=device,
                loader=val_loader,
                criterion=criterion,
                epoch_label=(f"Val Epoch {epoch}"),
                use_amp=use_amp,
                roi_size=args.patch_size,
                overlap=args.sw_overlap,
                sw_batch_size=args.sw_batch_size,
                dataset=args.dataset,
            )

        except KeyboardInterrupt:
            print("Training interrupted " "by user.")
            sys.exit(0)

        current_score = float(val_metrics["mean_dice"])

        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(current_score)
            else:
                scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])

        row = {
            "epoch": epoch,
            "dataset": args.dataset,
            "model": args.model,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_loss_seg": train_metrics["loss_seg"],
            "train_loss_dice": train_metrics["loss_dice"],
            "train_loss_ce": train_metrics["loss_ce"],
            **val_metrics,
        }

        append_log_csv(log_path, row)

        if best_score is None or current_score > best_score:
            print("Saving best model: " f"{best_score} -> " f"{current_score:.6f}")

            best_score = current_score

            save_checkpoint(
                save_path=(best_model_path),
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                train_metrics=(train_metrics),
                val_metrics=(val_metrics),
                best_score=(best_score),
                args=args,
            )

        else:
            print(
                "Not saving best. "
                "Current Mean Dice="
                f"{current_score:.6f}, "
                f"Best={best_score:.6f}"
            )

        print(
            f"Epoch {epoch} finished | "
            f"loss="
            f"{train_metrics['loss']:.6f} | "
            f"WT="
            f"{val_metrics['dice_wt']:.6f} | "
            f"TC="
            f"{val_metrics['dice_tc']:.6f} | "
            + (f"ET={val_metrics['dice_et']:.6f} | " if args.dataset != "ZZU" else "")
            + f"Mean Dice="
            f"{val_metrics['mean_dice']:.6f} | "
            f"best={best_score:.6f} | "
            f"lr={current_lr:.8f}"
        )

    # -----------------------------------------------------------------
    # Final test evaluation:
    # test is NOT used for model selection.
    # -----------------------------------------------------------------
    print("\nLoading best validation-Dice " "checkpoint for final TEST...")

    checkpoint = torch.load(str(best_model_path), map_location=device)

    unwrap_model(model).load_state_dict(extract_state_dict(checkpoint), strict=True)

    test_metrics = validate(
        model=model,
        device=device,
        loader=test_loader,
        criterion=criterion,
        epoch_label="TEST",
        use_amp=use_amp,
        roi_size=args.patch_size,
        overlap=args.sw_overlap,
        sw_batch_size=args.sw_batch_size,
        dataset=args.dataset,
    )

    print(
        "Final TEST | "
        f"WT={test_metrics['dice_wt']:.6f} | "
        f"TC={test_metrics['dice_tc']:.6f} | "
        + (f"ET={test_metrics['dice_et']:.6f} | " if args.dataset != "ZZU" else "")
        + f"Mean="
        f"{test_metrics['mean_dice']:.6f}"
    )

    print(f"Best checkpoint: " f"{best_model_path}")
    print(f"Fixed split CSV: " f"{split_csv}")


# =============================================================================
# 10. Arguments
# =============================================================================
def parse_patch_size(value: str) -> List[int]:
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]

    text = str(value).replace("x", ",").replace("X", ",")

    parts = [p.strip() for p in text.split(",") if p.strip()]

    if len(parts) == 1:
        return [int(parts[0])] * 3

    if len(parts) != 3:
        raise argparse.ArgumentTypeError("--patch-size must be " "64 or 64,64,64")

    return [int(x) for x in parts]


def parse_dataset(value: str) -> str:
    v = str(value).strip().lower()

    if v in {"brats", "brats2020"}:
        return "BraTS"

    if v in {"ucsf", "ucsf-pdgm", "ucsf_pdgm", "pdgm"}:
        return "UCSF"

    if v == "zzu":
        return "ZZU"

    raise argparse.ArgumentTypeError("--dataset must be " "BraTS, UCSF or ZZU")


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Segmentation training for "
            "survival-eligible BraTS2020 "
            "and UCSF-PDGM, with the original ZZU workflow."
        )
    )

    parser.add_argument(
        "--dataset", type=parse_dataset, default="UCSF", help="BraTS, UCSF or ZZU"
    )

    parser.add_argument(
        "--data-root",
        type=str,
        default="",
        help="MRI dataset directory; defaults to datasets/<dataset>.",
    )

    parser.add_argument(
        "--split-csv",
        type=str,
        default="",
        help=(
            "Optional override. "
            "By default, survival-only "
            "dataset-specific split CSVs "
            "are saved under "
            "splits/"
        ),
    )

    parser.add_argument(
        "--rebuild-split",
        action="store_true",
        help=(
            "Recreate the fixed 7:1:2 "
            "split instead of loading the "
            "existing split CSV."
        ),
    )

    # BraTS
    parser.add_argument(
        "--brats-survival-csv",
        type=str,
        default="",
        help=(
            "Optional explicit path to "
            "survival_info.csv. "
            "Otherwise auto-detected."
        ),
    )

    # UCSF
    parser.add_argument(
        "--ucsf-metadata-csv",
        type=str,
        default="",
        help=(
            "Optional explicit path to "
            "UCSF-PDGM metadata CSV. "
            "Otherwise auto-detected."
        ),
    )
    parser.add_argument(
        "--keep-ucsf-brats-overlap",
        action="store_true",
        default=True,
        help=(
            "Do NOT exclude UCSF subjects " "mapped to BraTS. This is now the default."
        ),
    )

    # Data
    parser.add_argument("--patch-size", type=parse_patch_size, default=[64, 64, 64])
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--foreground-prob", type=float, default=0.8)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--no-pin-memory", action="store_true")

    # Model
    parser.add_argument(
        "--model",
        type=str,
        default="sam_med3d",
        choices=[
            "nnunet",
            "segresnet",
            "transbts",
            "swin_unetr",
            "mednext",
            "sam_med3d",
        ],
    )
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--deep-supervision", action="store_true")

    # Pretrained / resume
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--pretrained-strict", action="store_true")
    parser.add_argument(
        "--load-seg-head", dest="load_seg_head", action="store_true", default=True
    )
    parser.add_argument(
        "--no-load-seg-head", dest="load_seg_head", action="store_false"
    )
    parser.add_argument("--resume", type=str, default="")

    # Loss
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--ce-weight", type=float, default=1.0)
    parser.add_argument("--include-background", action="store_true")
    parser.add_argument("--class-weights", type=float, nargs="+", default=None)

    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4, dest="lr")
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
    parser.add_argument("--plateau-patience", type=int, default=20)

    # Save
    parser.add_argument(
        "--save-dir", type=str, default=str(PROJECT_ROOT / "Trained_models")
    )
    parser.add_argument("--experiment-name", type=str, default="auto")

    parser.add_argument(
        "--sw-overlap",
        type=float,
        default=0.5,
        help="Validation/test sliding-window overlap; Gaussian blending.",
    )
    parser.add_argument(
        "--sw-batch-size",
        type=int,
        default=1,
        help="Number of inference patches processed together on the GPU.",
    )
    parser.add_argument(
        "--clinical-excel",
        type=str,
        default=str(PROJECT_ROOT / "zzu.xlsx"),
        help="ZZU clinical Excel table.",
    )
    parser.add_argument(
        "--sheet-name", type=str, default="Sheet1", help="ZZU Excel sheet name."
    )
    parser.add_argument(
        "--task",
        default="Seg",
        choices=["Seg"],
        help="Compatibility with original segmentation commands.",
    )
    args = parser.parse_args()
    if len(args.patch_size) != 3 or min(args.patch_size) <= 0:
        parser.error("--patch-size requires three positive dimensions.")
    if min(args.train_ratio, args.val_ratio, args.test_ratio) <= 0:
        parser.error("Train/validation/test ratios must all be positive.")

    expected_classes = 3 if args.dataset == "ZZU" else 4
    if args.num_classes is None:
        args.num_classes = expected_classes
    if args.dataset == "ZZU" and (not args.data_root or not args.clinical_excel):
        parser.error(
            "ZZU requires --data-root and --clinical-excel (defaults to project zzu.xlsx)."
        )
    if not 0 <= args.sw_overlap < 1 or args.sw_batch_size < 1:
        parser.error("--sw-overlap must be in [0,1); --sw-batch-size must be positive.")

    if args.num_classes != expected_classes:
        parser.error(
            f"{args.dataset} requires {expected_classes} segmentation classes."
        )

    ratio_sum = args.train_ratio + args.val_ratio + args.test_ratio

    if abs(ratio_sum - 1.0) > 1e-6:
        parser.error("train + val + test ratios " "must sum to 1.")

    if args.class_weights is not None and len(args.class_weights) != expected_classes:
        parser.error(f"--class-weights must contain {expected_classes} values.")

    if args.experiment_name == "auto":
        args.experiment_name = f"{args.model}_" f"{args.dataset.lower()}_seg"

    return args


# =============================================================================
# 11. Main
# =============================================================================
def main() -> None:
    args = get_args()
    train(args)


if __name__ == "__main__":
    main()
