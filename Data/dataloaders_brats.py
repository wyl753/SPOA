from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


# =============================================================================
# BraTS2020 dataloader
# =============================================================================
# Strategy used in this project:
#   1) ONLY patients with valid survival information are retained.
#   2) Filtering happens BEFORE train/valid/test splitting.
#   3) The generated split CSV is therefore a survival-only split and should
#      be reused later by train_surv.py.
#   4) Patients without survival information never enter segmentation training.
#
# Input modalities:
#   FLAIR / T1 / T1CE / T2
#
# Raw BraTS labels:
#   0 = background
#   1 = NCR/NET
#   2 = edema
#   4 = enhancing tumor
#
# Returned labels:
#   0 / 1 / 2 / 3  (raw label 4 is remapped to 3)
# =============================================================================


MODALITY_ORDER = ("flair", "t1", "t1ce", "t2")


def normalize_case_id(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if s.lower() in {"", "nan", "none", "null"}:
        return ""
    return s[:-2] if s.endswith(".0") else s


def parse_survival_days_and_event(x: Any) -> Tuple[Optional[float], Optional[int]]:
    """
    Project-compatible survival parser.

    Examples:
        350                     -> event=1
        "350"                   -> event=1
        "ALIVE (350 days later)"-> event=0
        "censored 350 days"     -> event=0
    """
    if pd.isna(x):
        return None, None

    s = str(x).strip()
    if s.lower() in {"", "nan", "none", "null", "na", "n/a", "unknown"}:
        return None, None

    nums = re.findall(r"[-+]?\d*\.?\d+", s.replace(",", ""))
    if not nums:
        return None, None

    days = float(nums[0])
    if not np.isfinite(days) or days <= 0:
        return None, None

    low = s.lower()
    event = 0 if ("alive" in low or "censor" in low) else 1
    return days, event


def encode_eor(eor: Any) -> np.ndarray:
    """
    EOR one-hot:
        GTR     -> [1,0,0]
        STR     -> [0,1,0]
        unknown -> [0,0,1]
    """
    if pd.isna(eor):
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    s = str(eor).strip().upper()
    if s == "GTR":
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    if s == "STR":
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)

    return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)


def find_column(
    df: pd.DataFrame, candidates: Sequence[str], required: bool = True
) -> Optional[str]:
    mapping = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

        hit = mapping.get(str(candidate).strip().lower())
        if hit is not None:
            return hit

    if required:
        raise KeyError(
            f"Cannot find columns {list(candidates)}. "
            f"Existing columns={list(df.columns)}"
        )

    return None


def _resolve_training_dir(root: Path) -> Path:
    candidates = [
        root,
        root / "MICCAI_BraTS2020_TrainingData",
        root / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData",
    ]

    for directory in candidates:
        if not directory.is_dir():
            continue

        if any(
            p.is_dir() and p.name.startswith("BraTS20_Training_")
            for p in directory.iterdir()
        ):
            return directory

    raise FileNotFoundError(
        "Cannot locate BraTS2020 TrainingData.\n"
        + "\n".join(f"  checked: {p}" for p in candidates)
    )


def _resolve_survival_csv(
    root: Path, train_dir: Path, survival_csv: Optional[str]
) -> Path:
    if survival_csv:
        p = Path(survival_csv)
        if not p.is_file():
            raise FileNotFoundError(f"BraTS survival CSV not found: {p}")
        return p

    candidates = [
        train_dir / "survival_info.csv",
        root / "survival_info.csv",
        root
        / "BraTS2020_TrainingData"
        / "MICCAI_BraTS2020_TrainingData"
        / "survival_info.csv",
    ]

    for p in candidates:
        if p.is_file():
            return p

    raise FileNotFoundError(
        "Cannot locate survival_info.csv automatically. " "Use --brats-survival-csv."
    )


def load_survival_table(survival_csv: Path) -> Dict[str, Dict[str, Any]]:
    df = pd.read_csv(survival_csv)

    id_col = find_column(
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
    survival_col = find_column(df, ["Survival_days", "Survival", "OS", "OS_days"])
    age_col = find_column(df, ["Age", "age"], required=False)
    eor_col = find_column(
        df, ["Extent_of_Resection", "Resection", "EOR"], required=False
    )
    event_col = find_column(
        df, ["Death", "death", "Event", "event", "OS_event"], required=False
    )

    records: Dict[str, Dict[str, Any]] = {}

    for _, row in df.iterrows():
        case_id = normalize_case_id(row[id_col])
        if not case_id:
            continue

        days, inferred_event = parse_survival_days_and_event(row[survival_col])
        if days is None:
            continue

        event = inferred_event

        if event_col is not None and not pd.isna(row[event_col]):
            raw = str(row[event_col]).strip().lower()

            if raw in {"1", "1.0", "dead", "death", "deceased", "yes", "true"}:
                event = 1
            elif raw in {"0", "0.0", "alive", "no", "false", "censored"}:
                event = 0

        if event not in {0, 1}:
            continue

        age = np.nan
        if age_col is not None:
            try:
                age = float(row[age_col])
            except Exception:
                age = np.nan

        eor_onehot = (
            encode_eor(row[eor_col]) if eor_col is not None else encode_eor(np.nan)
        )

        records[case_id] = {
            "case_id": case_id,
            "age": (float(age) if np.isfinite(age) else np.nan),
            "eor_onehot": eor_onehot,
            "survival_days": float(days),
            "os_months": float(days) / 30.4375,
            "death": int(event),
            "has_survival": 1,
        }

    print("[BraTS2020 survival table]")
    print(f"  CSV:           {survival_csv}")
    print(f"  Valid records: {len(records)}")

    return records


def _find_one(case_dir: Path, patterns: Sequence[str]) -> Optional[Path]:
    hits: List[Path] = []

    for pattern in patterns:
        hits.extend(case_dir.glob(pattern))

    hits = sorted(set(hits))
    return hits[0] if hits else None


def collect_cases(
    root: str | Path, survival_csv: Optional[str] = None
) -> List[Dict[str, Any]]:
    root = Path(root)
    train_dir = _resolve_training_dir(root)

    survival_path = _resolve_survival_csv(
        root=root, train_dir=train_dir, survival_csv=survival_csv
    )
    survival_records = load_survival_table(survival_path)

    cases: List[Dict[str, Any]] = []
    n_without_survival = 0
    missing_files: List[str] = []

    for case_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
        case_id = case_dir.name

        if case_id not in survival_records:
            n_without_survival += 1
            continue

        files = {
            "flair": _find_one(case_dir, ["*_flair.nii", "*_flair.nii.gz"]),
            "t1": _find_one(case_dir, ["*_t1.nii", "*_t1.nii.gz"]),
            "t1ce": _find_one(case_dir, ["*_t1ce.nii", "*_t1ce.nii.gz"]),
            "t2": _find_one(case_dir, ["*_t2.nii", "*_t2.nii.gz"]),
            "seg": _find_one(case_dir, ["*_seg.nii", "*_seg.nii.gz"]),
        }

        if any(value is None for value in files.values()):
            missing_files.append(case_id)
            continue

        record = dict(survival_records[case_id])
        record.update(files)
        cases.append(record)

    print("[BraTS2020 survival-only collection]")
    print(f"  Training dir:           {train_dir}")
    print(f"  Image+seg+survival:     {len(cases)}")
    print(f"  Without valid survival: {n_without_survival}")
    print(f"  Missing image/seg:      {len(missing_files)}")

    if missing_files:
        print(f"  First missing cases:    " f"{missing_files[:10]}")

    if not cases:
        raise RuntimeError(
            "No BraTS cases with image + segmentation " "+ valid survival were found."
        )

    return cases


def save_split_csv(
    train_cases: Sequence[Dict[str, Any]],
    val_cases: Sequence[Dict[str, Any]],
    test_cases: Sequence[Dict[str, Any]],
    split_csv_path: str | Path,
) -> None:
    p = Path(split_csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    with p.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "split"])
        writer.writeheader()

        for split, cases in [
            ("train", train_cases),
            ("valid", val_cases),
            ("test", test_cases),
        ]:
            for case in cases:
                writer.writerow({"case_id": case["case_id"], "split": split})

    print(f"[BraTS2020] Split CSV saved: {p}")


def load_split_csv(
    cases: Sequence[Dict[str, Any]], split_csv_path: str | Path
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = Path(split_csv_path)
    df = pd.read_csv(p)

    required = {"case_id", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"{p} must contain columns: " f"{sorted(required)}")

    df["case_id"] = df["case_id"].map(normalize_case_id)

    df["split"] = (
        df["split"].astype(str).str.strip().str.lower().replace({"val": "valid"})
    )

    case_map = {case["case_id"]: case for case in cases}

    eligible_ids = set(case_map)
    csv_ids = set(df["case_id"])

    missing = sorted(eligible_ids - csv_ids)
    extra = sorted(csv_ids - eligible_ids)

    if missing:
        raise ValueError(
            f"Existing BraTS split CSV misses "
            f"{len(missing)} currently eligible cases. "
            "Run with --rebuild-split.\n"
            f"First missing: {missing[:10]}"
        )

    if extra:
        print(
            f"[BraTS2020] Existing split contains "
            f"{len(extra)} currently ineligible IDs; ignored."
        )

    out: Dict[str, List[Dict[str, Any]]] = {}

    for split in ["train", "valid", "test"]:
        ids = df.loc[df["split"] == split, "case_id"].tolist()

        out[split] = [case_map[case_id] for case_id in ids if case_id in case_map]

    if df["case_id"].duplicated().any():
        raise ValueError(
            "Split CSV contains duplicate patient IDs (possibly across groups)."
        )
    if not df["split"].isin(["train", "valid", "test"]).all():
        raise ValueError("Split CSV contains an invalid split name.")
    if any(not out[key] for key in ("train", "valid", "test")):
        raise ValueError("Train, valid and test must all be non-empty.")

    return (out["train"], out["valid"], out["test"])


def split_cases(
    cases: Sequence[Dict[str, Any]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    split_csv_path: str | Path,
    load_existing_split: bool = True,
    force_rebuild_split: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = Path(split_csv_path)

    if p.is_file() and load_existing_split and not force_rebuild_split:
        print(f"[BraTS2020] Loading fixed split: {p}")
        return load_split_csv(cases, p)

    rng = np.random.RandomState(seed)
    order = np.arange(len(cases))
    rng.shuffle(order)

    shuffled = [cases[i] for i in order]

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_cases = shuffled[:n_train]
    val_cases = shuffled[n_train : n_train + n_val]
    test_cases = shuffled[n_train + n_val :]

    save_split_csv(train_cases, val_cases, test_cases, p)

    return (train_cases, val_cases, test_cases)


def load_nii(path: str | Path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def normalize_nonzero_zscore(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=True)

    mask = np.isfinite(image) & (image != 0)

    if not np.any(mask):
        return np.nan_to_num(image, copy=False)

    values = image[mask]
    mean = float(values.mean())
    std = float(values.std())

    if std < 1e-8:
        std = 1.0

    image[mask] = (image[mask] - mean) / std

    image[~np.isfinite(image)] = 0.0
    return image


def remap_segmentation(seg: np.ndarray) -> np.ndarray:
    seg = np.rint(seg).astype(np.int64)

    seg[seg == 4] = 3

    valid = np.isin(seg, [0, 1, 2, 3])

    if not np.all(valid):
        bad = np.unique(seg[~valid])
        raise ValueError(f"Unexpected BraTS labels: " f"{bad.tolist()}")

    return seg


def pad_to_patch(
    image: np.ndarray, seg: np.ndarray, patch_size: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    _, d, h, w = image.shape
    pd_, ph, pw = [int(x) for x in patch_size]

    pads = []
    for size, target in [(d, pd_), (h, ph), (w, pw)]:
        total = max(0, target - size)
        before = total // 2
        after = total - before
        pads.append((before, after))

    image = np.pad(
        image, ((0, 0), pads[0], pads[1], pads[2]), mode="constant", constant_values=0
    )

    seg = np.pad(seg, (pads[0], pads[1], pads[2]), mode="constant", constant_values=0)

    return image, seg


def random_crop_3d(
    image: np.ndarray,
    seg: np.ndarray,
    patch_size: Sequence[int],
    foreground_prob: float,
) -> Tuple[np.ndarray, np.ndarray]:
    image, seg = pad_to_patch(image, seg, patch_size)

    _, d, h, w = image.shape
    pd_, ph, pw = [int(x) for x in patch_size]

    use_foreground = np.random.rand() < foreground_prob and np.any(seg > 0)

    if use_foreground:
        coords = np.argwhere(seg > 0)
        center = coords[np.random.randint(len(coords))]

        z0 = int(
            np.clip(
                center[0] - np.random.randint(max(1, pd_ // 4), max(2, 3 * pd_ // 4)),
                0,
                d - pd_,
            )
        )
        y0 = int(
            np.clip(
                center[1] - np.random.randint(max(1, ph // 4), max(2, 3 * ph // 4)),
                0,
                h - ph,
            )
        )
        x0 = int(
            np.clip(
                center[2] - np.random.randint(max(1, pw // 4), max(2, 3 * pw // 4)),
                0,
                w - pw,
            )
        )
    else:
        z0 = np.random.randint(0, max(1, d - pd_ + 1))
        y0 = np.random.randint(0, max(1, h - ph + 1))
        x0 = np.random.randint(0, max(1, w - pw + 1))

    return (
        image[:, z0 : z0 + pd_, y0 : y0 + ph, x0 : x0 + pw],
        seg[z0 : z0 + pd_, y0 : y0 + ph, x0 : x0 + pw],
    )


def center_crop_3d(
    image: np.ndarray, seg: np.ndarray, patch_size: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    image, seg = pad_to_patch(image, seg, patch_size)

    _, d, h, w = image.shape
    pd_, ph, pw = [int(x) for x in patch_size]

    z0 = (d - pd_) // 2
    y0 = (h - ph) // 2
    x0 = (w - pw) // 2

    return (
        image[:, z0 : z0 + pd_, y0 : y0 + ph, x0 : x0 + pw],
        seg[z0 : z0 + pd_, y0 : y0 + ph, x0 : x0 + pw],
    )


def random_flip_3d(
    image: np.ndarray, seg: np.ndarray, p: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    for spatial_axis in range(3):
        if np.random.rand() < p:
            image = np.flip(image, axis=spatial_axis + 1)
            seg = np.flip(seg, axis=spatial_axis)

    return (np.ascontiguousarray(image), np.ascontiguousarray(seg))


def random_intensity_shift_scale(image: np.ndarray, p: float = 0.3) -> np.ndarray:
    image = image.copy()

    for channel in range(image.shape[0]):
        if np.random.rand() < p:
            scale = np.random.uniform(0.90, 1.10)
            shift = np.random.uniform(-0.10, 0.10)

            mask = image[channel] != 0

            image[channel, mask] = image[channel, mask] * scale + shift

    return image


def training_age_stats(train_cases: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    values = np.asarray(
        [float(case["age"]) for case in train_cases if np.isfinite(case["age"])],
        dtype=float,
    )

    if len(values) == 0:
        return 0.0, 1.0

    mean = float(values.mean())
    std = float(values.std())

    return (mean, max(std, 1e-8))


class BraTS2020SurvivalOnlyDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[Dict[str, Any]],
        mode: str,
        patch_size: Sequence[int],
        foreground_prob: float,
        augment: bool,
        age_mean: float,
        age_std: float,
    ) -> None:
        self.cases = list(cases)
        self.mode = str(mode)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.foreground_prob = float(foreground_prob)
        self.augment = bool(augment and self.mode == "train")
        self.age_mean = float(age_mean)
        self.age_std = max(float(age_std), 1e-8)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int):
        case = self.cases[idx]

        images = []

        for modality in MODALITY_ORDER:
            image = normalize_nonzero_zscore(load_nii(case[modality]))
            images.append(image)

        # [C, X, Y, Z]
        image = np.stack(images, axis=0)

        seg = remap_segmentation(load_nii(case["seg"]))

        spatial_shapes = {tuple(x.shape) for x in images}
        spatial_shapes.add(tuple(seg.shape))

        if len(spatial_shapes) != 1:
            raise ValueError(
                f"Shape mismatch for " f"{case['case_id']}: " f"{spatial_shapes}"
            )

        # [C, D, H, W], [D, H, W]
        image = np.transpose(image, (0, 3, 1, 2)).astype(np.float32, copy=False)

        seg = np.transpose(seg, (2, 0, 1)).astype(np.int64, copy=False)

        if self.mode == "train":
            image, seg = random_crop_3d(
                image, seg, self.patch_size, self.foreground_prob
            )
        # Validation/test retain the full volume for sliding-window inference.

        if self.augment:
            image, seg = random_flip_3d(image, seg, p=0.5)
            image = random_intensity_shift_scale(image, p=0.3)

        age = float(case["age"]) if np.isfinite(case["age"]) else self.age_mean

        age_z = (age - self.age_mean) / self.age_std

        clinical = np.concatenate(
            [
                np.asarray([age_z], dtype=np.float32),
                np.asarray(case["eor_onehot"], dtype=np.float32),
            ],
            axis=0,
        )

        target = {
            "seg": torch.from_numpy(np.ascontiguousarray(seg)).long(),
            "clinical": torch.from_numpy(clinical).float(),
            "survival_days": torch.tensor(case["survival_days"], dtype=torch.float32),
            "os_months": torch.tensor(case["os_months"], dtype=torch.float32),
            "death": torch.tensor(case["death"], dtype=torch.float32),
            "has_survival": torch.tensor(1.0, dtype=torch.float32),
            "case_id": case["case_id"],
        }

        return (torch.from_numpy(np.ascontiguousarray(image)).float(), target)


def get_dataloaders(
    root: str | Path,
    survival_csv: Optional[str] = None,
    batch_size: int = 8,
    patch_size: Sequence[int] = (64, 64, 64),
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
    foreground_prob: float = 0.8,
    augment: bool = True,
    split_csv_path: str = "./splits/BraTS_survival_split.csv",
    load_existing_split: bool = True,
    force_rebuild_split: bool = False,
):
    ratio_sum = train_ratio + val_ratio + test_ratio

    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + " "test_ratio must equal 1.")

    all_cases = collect_cases(root=root, survival_csv=survival_csv)

    (train_cases, val_cases, test_cases) = split_cases(
        cases=all_cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        split_csv_path=split_csv_path,
        load_existing_split=load_existing_split,
        force_rebuild_split=force_rebuild_split,
    )

    age_mean, age_std = training_age_stats(train_cases)

    print("[BraTS2020 survival-only split]")
    print(f"  Total:          {len(all_cases)}")
    print(f"  Train:          {len(train_cases)}")
    print(f"  Valid:          {len(val_cases)}")
    print(f"  Test:           {len(test_cases)}")
    print(f"  Age mean/std:   " f"{age_mean:.4f} / {age_std:.4f}")
    print("  Clinical dim:   4")

    train_dataset = BraTS2020SurvivalOnlyDataset(
        train_cases,
        mode="train",
        patch_size=patch_size,
        foreground_prob=foreground_prob,
        augment=augment,
        age_mean=age_mean,
        age_std=age_std,
    )
    val_dataset = BraTS2020SurvivalOnlyDataset(
        val_cases,
        mode="valid",
        patch_size=patch_size,
        foreground_prob=foreground_prob,
        augment=False,
        age_mean=age_mean,
        age_std=age_std,
    )
    test_dataset = BraTS2020SurvivalOnlyDataset(
        test_cases,
        mode="test",
        patch_size=patch_size,
        foreground_prob=foreground_prob,
        augment=False,
        age_mean=age_mean,
        age_std=age_std,
    )

    common = {
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": (num_workers > 0),
    }

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, **common
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, drop_last=False, **common
    )
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, drop_last=False, **common
    )

    return (train_loader, val_loader, test_loader)
