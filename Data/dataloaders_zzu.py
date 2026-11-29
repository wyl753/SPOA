# Data/zzu_seg_surv_dataloaders.py
# Custom glioma dataset dataloader for segmentation + Cox survival prognosis
#
# Image structure:
# root/
# ├── XXXXXXX/
# │   ├── FLAIR_to_MNI.nii.gz
# │   ├── T1C_to_MNI.nii.gz
# │   ├── T1WI_to_MNI.nii.gz
# │   ├── T2WI_to_MNI.nii.gz
# │   ├── WT_to_MNI.nii.gz
# │   ├── TC_to_MNI.nii.gz
# │   └── brain_mask_mni.nii.gz
#
# Segmentation classes constructed from brain-mask-cleaned WT/TC:
#   0 = background
#   1 = WT excluding TC
#   2 = TC
#
# Before label construction:
#   WT = WT ∩ brain_mask
#   TC = TC ∩ brain_mask
# This removes coarse physician annotations outside the intracranial brain mask.
# Region metrics:
#   WT = seg > 0
#   TC = seg == 2
#
# IMPORTANT:
# Segmentation training and survival training use the SAME image loading,
# normalization, crop, augmentation and split logic. There is intentionally
# no only_survival_labeled argument because all included patients have OS.

import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# =========================================================
# 1. Constants / column names
# =========================================================
ID_COL = "住院号"

CLINICAL_COLUMNS = {
    "sex": "性别",
    "age": "年龄",
    "kps": "术前KPS值",
    "resection": "切除范围（全切=1/未全切=2）",
    "radiotherapy": "放疗（是1否2）",
    "chemotherapy": "化疗（是1否2）",
    "ki67": "Ki67增殖指数",
    "idh1": "IDH1突变（是1否0）",
    "idh2": "IDH2突变（是1否0）",
    "idh": "IDH突变（是1否0）",
}

# The uploaded Excel contains a long WHO column name with variable spaces.
# Resolve it by keyword rather than hard-coding the complete header.
WHO2021_COLUMN_KEYWORD = "WHO三分型"

DEATH_COL = "死亡（是1否2）"
OS_COL = "总生存期OS（月）"

# Final clinical vector order, clinical_dim = 10:
#
#  0 sex
#  1 age_z
#  2 kps_z
#  3 resection
#  4 radiotherapy
#  5 chemotherapy
#  6 ki67_z
#  7 WHO2021 astrocytoma, IDH-mutant
#  8 WHO2021 oligodendroglioma, IDH-mutant + 1p/19q-codeleted
#  9 WHO2021 glioblastoma, IDH-wildtype
#
# WHO 2021 is one-hot encoded instead of using the raw 1/2/3 code,
# because the three diagnostic groups are nominal categories, not an
# ordered continuous variable.
CLINICAL_FEATURE_NAMES = (
    "sex",
    "age_z",
    "kps_z",
    "resection",
    "radiotherapy",
    "chemotherapy",
    "ki67_z",
    "who2021_astrocytoma_idh_mut",
    "who2021_oligodendroglioma_idh_mut_1p19q_codel",
    "who2021_glioblastoma_idh_wildtype",
)

# User-specified missing sentinel for clinical features.
MISSING_CODE = 3.0

# Keep the same modality order as the previous BraTS style:
# flair, t1, t1ce, t2 -> here: FLAIR, T1WI, T1C, T2WI
DEFAULT_MODALITY_ORDER = ("flair", "t1", "t1ce", "t2")


# =========================================================
# 2. Reproducibility
# =========================================================
def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =========================================================
# 3. NIfTI loading and image normalization
# =========================================================
def load_nii(path: Path) -> np.ndarray:
    """Load NIfTI as float32 ndarray; nibabel usually returns [H, W, D]."""
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def zscore_normalize_nonzero(img: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Same preprocessing used in the previous BraTS dataloader:
    z-score using non-zero brain region only; background remains zero.
    """
    img = img.astype(np.float32, copy=False)
    mask = img != 0

    if np.any(mask):
        mean = float(img[mask].mean())
        std = float(img[mask].std())
        img = (img - mean) / (std + eps)
        img[~mask] = 0.0
    else:
        img = np.zeros_like(img, dtype=np.float32)

    return img.astype(np.float32, copy=False)


# =========================================================
# 4. WT / TC -> 3-class segmentation target
# =========================================================
def build_wt_tc_seg(wt: np.ndarray, tc: np.ndarray) -> np.ndarray:
    """
    Convert two binary masks to one 3-class label map.

    Output:
        0 = background
        1 = WT excluding TC
        2 = TC

    Because TC is biologically a subset of WT, WT evaluation can simply use
    seg > 0. If a few TC voxels are outside the supplied WT mask, assigning
    TC last still keeps those voxels in the network's WT region (seg > 0).
    """
    if wt.shape != tc.shape:
        raise ValueError(f"WT/TC shape mismatch: WT={wt.shape}, TC={tc.shape}")

    wt_mask = wt > 0
    tc_mask = tc > 0

    seg = np.zeros(wt.shape, dtype=np.int64)
    seg[wt_mask] = 1
    seg[tc_mask] = 2
    return seg


# =========================================================
# 5. Clinical table helpers
# =========================================================
def normalize_case_id(x: Union[str, int, float]) -> str:
    """Normalize hospital ID so Excel IDs can match patient folder names."""
    if pd.isna(x):
        return ""

    s = str(x).strip()
    if s.lower() in {"", "nan", "none"}:
        return ""

    if s.endswith(".0"):
        s = s[:-2]

    return s


def _is_missing(x: Any) -> bool:
    if pd.isna(x):
        return True
    s = str(x).strip().lower()
    return s in {"", "nan", "none", "na", "n/a", "null", "未知", "缺失", "不详", "-", "--"}


def _to_float_or_none(x: Any) -> Optional[float]:
    if _is_missing(x):
        return None
    try:
        return float(str(x).strip())
    except Exception:
        return None


def encode_binary_12(x: Any, missing_code: float = MISSING_CODE) -> float:
    """
    For columns encoded as 1=yes/positive, 2=no/negative:
        1 -> 1
        2 -> 0
        missing/unknown -> 3

    Also accepts common Chinese/English text values.
    """
    if _is_missing(x):
        return float(missing_code)

    s = str(x).strip().lower()
    if s in {"1", "1.0", "是", "有", "yes", "y", "true", "全切", "gtr"}:
        return 1.0
    if s in {"2", "2.0", "否", "无", "no", "n", "false", "未全切", "非全切", "str"}:
        return 0.0

    return float(missing_code)


def encode_binary_10(x: Any, missing_code: float = MISSING_CODE) -> float:
    """
    For columns encoded as 1=yes/mutant, 0=no/wild-type:
        1 -> 1
        0 -> 0
        missing/unknown -> 3
    """
    if _is_missing(x):
        return float(missing_code)

    s = str(x).strip().lower()
    if s in {"1", "1.0", "是", "有", "yes", "y", "true", "突变", "mutant", "mutation"}:
        return 1.0
    if s in {
        "0",
        "0.0",
        "否",
        "无",
        "no",
        "n",
        "false",
        "野生型",
        "wildtype",
        "wild-type",
        "wt",
    }:
        return 0.0

    return float(missing_code)


def encode_sex(x: Any, missing_code: float = MISSING_CODE) -> float:
    """
    Sex encoding:
        male   -> 1
        female -> 0
        missing/unknown -> 3
    """
    if _is_missing(x):
        return float(missing_code)

    s = str(x).strip().lower()
    if s in {"男", "男性", "male", "m", "1", "1.0"}:
        return 1.0
    if s in {"女", "女性", "female", "f", "0", "0.0", "2", "2.0"}:
        return 0.0

    return float(missing_code)


def find_column_by_keyword(columns: Sequence[str], keyword: str) -> Optional[str]:
    """Return the first Excel column whose name contains the keyword."""
    matches = [str(c) for c in columns if keyword in str(c)]
    if len(matches) == 0:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"Multiple Excel columns contain keyword {keyword!r}: {matches}"
        )
    return matches[0]


def parse_ki67_fraction(x: Any) -> Optional[float]:
    """
    Parse Ki67 proliferation index as a fraction in [0, 1].

    Accepted examples:
        0.10  -> 0.10
        10%   -> 0.10
        10    -> 0.10

    The uploaded table currently uses fraction-style values such as
    0.1, 0.2 and 0.4. Ki67 is later z-scored using TRAIN-set statistics.
    """
    if _is_missing(x):
        return None

    s = str(x).strip().replace("％", "%")
    had_percent_sign = s.endswith("%")
    if had_percent_sign:
        s = s[:-1].strip()

    try:
        value = float(s)
    except Exception:
        return None

    if not np.isfinite(value) or value < 0:
        return None

    if had_percent_sign:
        value = value / 100.0
    elif value > 1.0 and value <= 100.0:
        # Allow Excel entries such as 10, 20, 40 to mean 10%, 20%, 40%.
        value = value / 100.0

    if value > 1.0:
        return None

    return float(value)


def encode_who2021_three_class(x: Any) -> np.ndarray:
    """
    WHO 2021 integrated diagnosis, one-hot encoded as 3 dimensions:

        1 -> [1, 0, 0]
             Astrocytoma, IDH-mutant

        2 -> [0, 1, 0]
             Oligodendroglioma, IDH-mutant and 1p/19q-codeleted

        3 -> [0, 0, 1]
             Glioblastoma, IDH-wildtype

    Missing/unknown -> [0, 0, 0].

    All-zero is used for unknown because the three valid groups are mutually
    exclusive; this avoids imposing an artificial ordinal relation 1 < 2 < 3.
    """
    if _is_missing(x):
        return np.zeros(3, dtype=np.float32)

    s = str(x).strip().lower()

    class1 = {
        "1",
        "1.0",
        "星形细胞瘤",
        "星形细胞瘤，idh突变",
        "星形细胞瘤,idh突变",
        "astrocytoma",
        "astrocytoma idh-mutant",
    }
    class2 = {
        "2",
        "2.0",
        "少突胶质细胞瘤",
        "少突胶质细胞瘤，idh突变，1p19q共缺失",
        "少突胶质细胞瘤,idh突变,1p19q共缺失",
        "oligodendroglioma",
    }
    class3 = {
        "3",
        "3.0",
        "胶质母细胞瘤",
        "胶质母细胞瘤，idh-野生型",
        "胶质母细胞瘤,idh-野生型",
        "glioblastoma",
        "glioblastoma idh-wildtype",
    }

    if s in class1:
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    if s in class2:
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    if s in class3:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    # Numeric fallback.
    try:
        code = int(float(s))
    except Exception:
        return np.zeros(3, dtype=np.float32)

    if code == 1:
        return np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    if code == 2:
        return np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    if code == 3:
        return np.asarray([0.0, 0.0, 1.0], dtype=np.float32)

    return np.zeros(3, dtype=np.float32)


def parse_death_event(x: Any) -> int:
    """
    Outcome coding from Excel:
        death=1 -> event=1
        death=2 -> event=0 (censored/alive)

    Outcome is required; invalid/missing values raise an error instead of being
    silently converted to a clinical missing code.
    """
    if _is_missing(x):
        raise ValueError("Death outcome is missing")

    s = str(x).strip().lower()
    if s in {"1", "1.0", "是", "死亡", "dead", "yes", "y"}:
        return 1
    if s in {"2", "2.0", "否", "生存", "存活", "alive", "no", "n", "0", "0.0"}:
        return 0

    raise ValueError(f"Unsupported death encoding: {x!r}")


def read_clinical_excel(
    excel_path: Union[str, Path], sheet_name: Union[str, int] = "Sheet1"
) -> Dict[str, dict]:
    """
    Read the clinical Excel table.

    Clinical variables may be missing.
    OS and death are required for every included patient.
    """
    excel_path = Path(excel_path)
    if not excel_path.is_file():
        raise FileNotFoundError(f"Clinical Excel not found: {excel_path}")

    df = pd.read_excel(excel_path, sheet_name=sheet_name)

    who2021_col = find_column_by_keyword(df.columns, WHO2021_COLUMN_KEYWORD)

    required_columns = [ID_COL, *CLINICAL_COLUMNS.values(), DEATH_COL, OS_COL]
    missing_cols = [c for c in required_columns if c not in df.columns]

    if who2021_col is None:
        missing_cols.append(f"<column containing {WHO2021_COLUMN_KEYWORD!r}>")

    if missing_cols:
        raise ValueError(
            f"Missing required columns in {excel_path}: {missing_cols}\n"
            f"Existing columns: {list(df.columns)}"
        )

    print(f"  WHO 2021 column:  {who2021_col}")

    records: Dict[str, dict] = {}
    duplicate_ids: List[str] = []
    invalid_outcomes: List[Tuple[str, str]] = []

    for row_idx, row in df.iterrows():
        case_id = normalize_case_id(row[ID_COL])
        if case_id == "":
            continue

        if case_id in records:
            duplicate_ids.append(case_id)
            continue

        os_months = _to_float_or_none(row[OS_COL])
        try:
            death = parse_death_event(row[DEATH_COL])
        except ValueError as e:
            invalid_outcomes.append((case_id, str(e)))
            continue

        if os_months is None or not np.isfinite(os_months) or os_months <= 0:
            invalid_outcomes.append((case_id, f"invalid OS={row[OS_COL]!r}"))
            continue

        age = _to_float_or_none(row[CLINICAL_COLUMNS["age"]])
        kps = _to_float_or_none(row[CLINICAL_COLUMNS["kps"]])
        ki67 = parse_ki67_fraction(row[CLINICAL_COLUMNS["ki67"]])
        who2021 = encode_who2021_three_class(row[who2021_col])

        records[case_id] = {
            "case_id": case_id,
            # raw continuous variables; normalized after train split
            "age": age,
            "kps": kps,
            "ki67": ki67,
            # WHO 2021 integrated diagnosis: 3-dim one-hot, missing=[0,0,0]
            "who2021": who2021,
            # categorical variables already mapped to 0 / 1 / 3
            "sex": encode_sex(row[CLINICAL_COLUMNS["sex"]]),
            "resection": encode_binary_12(row[CLINICAL_COLUMNS["resection"]]),
            "radiotherapy": encode_binary_12(row[CLINICAL_COLUMNS["radiotherapy"]]),
            "chemotherapy": encode_binary_12(row[CLINICAL_COLUMNS["chemotherapy"]]),
            "idh1": encode_binary_10(row[CLINICAL_COLUMNS["idh1"]]),
            "idh2": encode_binary_10(row[CLINICAL_COLUMNS["idh2"]]),
            "idh": encode_binary_10(row[CLINICAL_COLUMNS["idh"]]),
            # survival outcomes
            "os_months": float(os_months),
            "survival_days": float(os_months) * 30.4375,
            "death": int(death),
            "has_survival": 1,
        }

    print("[ZZU Clinical] Excel parsing")
    print(f"  Excel:            {excel_path}")
    print(f"  Sheet:            {sheet_name}")
    print(f"  Valid records:    {len(records)}")
    print(f"  Duplicate IDs:    {len(duplicate_ids)}")
    print(f"  Invalid outcomes: {len(invalid_outcomes)}")

    if duplicate_ids:
        print(f"  Duplicate examples: {duplicate_ids[:10]}")
    if invalid_outcomes:
        print(f"  Invalid outcome examples: {invalid_outcomes[:10]}")

    if len(records) == 0:
        raise RuntimeError(f"No valid clinical records found in {excel_path}")

    return records


# =========================================================
# 6. Case file collection
# =========================================================
def find_case_files(case_dir: Path) -> dict:
    case_dir = Path(case_dir)
    return {
        "case_id": normalize_case_id(case_dir.name),
        "flair": case_dir / "FLAIR_to_MNI.nii.gz",
        "t1": case_dir / "T1WI_to_MNI.nii.gz",
        "t1ce": case_dir / "T1C_to_MNI.nii.gz",
        "t2": case_dir / "T2WI_to_MNI.nii.gz",
        "wt": case_dir / "WT_to_MNI.nii.gz",
        "tc": case_dir / "TC_to_MNI.nii.gz",
        "brain_mask": case_dir / "brain_mask_to_mni.nii.gz",
    }


def collect_cases(
    root: Union[str, Path],
    clinical_excel: Union[str, Path],
    sheet_name: Union[str, int] = "Sheet1",
    require_seg: bool = True,
) -> List[dict]:
    """
    Keep only patients that have:
      1) a matching hospital ID in Excel;
      2) all four MRI modalities;
      3) WT/TC masks and brain_mask_mni.nii.gz when require_seg=True;
      4) valid OS and death outcomes.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Image root does not exist: {root}")

    clinical_records = read_clinical_excel(clinical_excel, sheet_name=sheet_name)

    cases: List[dict] = []
    skipped_no_excel: List[str] = []
    skipped_missing_files: List[Tuple[str, List[str]]] = []

    case_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    required_keys = ["flair", "t1", "t1ce", "t2"]
    if require_seg:
        required_keys += ["wt", "tc", "brain_mask"]

    for case_dir in case_dirs:
        files = find_case_files(case_dir)
        case_id = files["case_id"]

        if case_id == "":
            continue

        if case_id not in clinical_records:
            skipped_no_excel.append(case_id)
            continue

        missing_keys = [k for k in required_keys if not files[k].is_file()]
        if missing_keys:
            skipped_missing_files.append((case_id, missing_keys))
            continue

        case_info = dict(files)
        case_info.update(clinical_records[case_id])
        cases.append(case_info)

    print("[ZZU Seg+Surv] Case collection")
    print(f"  Image root:        {root}")
    print(f"  Patient folders:   {len(case_dirs)}")
    print(f"  Valid cases:       {len(cases)}")
    print(f"  No Excel match:    {len(skipped_no_excel)}")
    print(f"  Missing NIfTI:     {len(skipped_missing_files)}")

    if skipped_no_excel:
        print(f"  No Excel examples: {skipped_no_excel[:10]}")
    if skipped_missing_files:
        print(f"  Missing examples:  {skipped_missing_files[:10]}")

    if len(cases) == 0:
        raise RuntimeError(f"No valid cases found under {root}")

    return cases


# =========================================================
# 7. Split helpers: train / valid / test = 7 : 1 : 2
# =========================================================
def train_valid_test_split(
    cases: List[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict]]:
    if len(cases) < 3:
        raise ValueError("At least 3 cases are required for train/valid/test split.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must be 1.0, got {ratio_sum}"
        )

    rng = np.random.RandomState(seed)
    cases = list(cases)
    rng.shuffle(cases)

    n_total = len(cases)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))

    n_train = max(1, min(n_train, n_total - 2))
    n_val = max(1, min(n_val, n_total - n_train - 1))

    train_cases = cases[:n_train]
    valid_cases = cases[n_train : n_train + n_val]
    test_cases = cases[n_train + n_val :]

    return train_cases, valid_cases, test_cases


def save_split_csv(
    train_cases: List[dict],
    valid_cases: List[dict],
    test_cases: List[dict],
    save_path: Optional[Union[str, Path]],
):
    if save_path is None or str(save_path).strip() == "":
        return

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for split_name, split_cases in [
        ("train", train_cases),
        ("valid", valid_cases),
        ("test", test_cases),
    ]:
        for c in split_cases:
            rows.append({"case_id": c["case_id"], "split": split_name})

    pd.DataFrame(rows).to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"[ZZU Seg+Surv] Split CSV saved to: {save_path}")


def load_split_csv(
    all_cases: List[dict], split_csv_path: Union[str, Path]
) -> Tuple[List[dict], List[dict], List[dict]]:
    split_csv_path = Path(split_csv_path)
    if not split_csv_path.is_file():
        raise FileNotFoundError(f"split_csv_path not found: {split_csv_path}")

    df = pd.read_csv(split_csv_path)
    if "case_id" not in df.columns or "split" not in df.columns:
        raise ValueError(
            f"Split CSV must contain case_id and split columns: {split_csv_path}"
        )

    case_map = {normalize_case_id(c["case_id"]): c for c in all_cases}
    split_cases = {"train": [], "valid": [], "test": []}
    missing_ids: List[str] = []

    for _, row in df.iterrows():
        cid = normalize_case_id(row["case_id"])
        split_name = str(row["split"]).strip().lower()

        if split_name in {"val", "validation"}:
            split_name = "valid"
        if split_name not in split_cases:
            raise ValueError(f"Unexpected split value: {row['split']!r}")

        if cid not in case_map:
            missing_ids.append(cid)
            continue

        split_cases[split_name].append(case_map[cid])

    if missing_ids:
        print(
            f"[ZZU Seg+Surv] Warning: {len(missing_ids)} IDs in split CSV are absent from current valid data"
        )
        print(f"  Examples: {missing_ids[:10]}")

    if any(len(split_cases[k]) == 0 for k in ("train", "valid", "test")):
        raise RuntimeError(
            "Loaded split has an empty subset: "
            f"train={len(split_cases['train'])}, "
            f"valid={len(split_cases['valid'])}, "
            f"test={len(split_cases['test'])}"
        )

    print(f"[ZZU Seg+Surv] Split CSV loaded from: {split_csv_path}")
    return split_cases["train"], split_cases["valid"], split_cases["test"]


# =========================================================
# 8. Clinical statistics (fit on TRAIN only)
# =========================================================
def fit_train_statistics(train_cases: List[dict]) -> Dict[str, float]:
    def _mean_std(key: str) -> Tuple[float, float]:
        values = [
            float(c[key])
            for c in train_cases
            if c[key] is not None and np.isfinite(c[key])
        ]
        if not values:
            return 0.0, 1.0
        arr = np.asarray(values, dtype=np.float32)
        return float(arr.mean()), float(arr.std() + 1e-8)

    age_mean, age_std = _mean_std("age")
    kps_mean, kps_std = _mean_std("kps")
    ki67_mean, ki67_std = _mean_std("ki67")

    surv = np.asarray(
        [float(c["survival_days"]) for c in train_cases], dtype=np.float32
    )
    survival_mean = float(surv.mean())
    survival_std = float(surv.std() + 1e-8)

    stats = {
        "age_mean": age_mean,
        "age_std": age_std,
        "kps_mean": kps_mean,
        "kps_std": kps_std,
        "ki67_mean": ki67_mean,
        "ki67_std": ki67_std,
        "survival_mean": survival_mean,
        "survival_std": survival_std,
    }

    print("[ZZU Seg+Surv] Train statistics")
    print(f"  Age mean/std:      {age_mean:.4f} / {age_std:.4f}")
    print(f"  KPS mean/std:      {kps_mean:.4f} / {kps_std:.4f}")
    print(f"  Ki67 mean/std:     {ki67_mean:.4f} / {ki67_std:.4f} (fraction)")
    print(f"  Survival mean/std: {survival_mean:.4f} / {survival_std:.4f} days")

    return stats


def build_clinical_vector(case: dict, stats: Dict[str, float]) -> np.ndarray:
    """
    clinical_dim = 10

    [
        sex,                 # male=1, female=0, missing=3
        age_z,               # train-set z-score; missing=3
        kps_z,               # train-set z-score; missing=3
        resection,           # total=1, non-total=0, missing=3
        radiotherapy,        # yes=1, no=0, missing=3
        chemotherapy,        # yes=1, no=0, missing=3
        ki67_z,              # train-set z-score; missing=3
        who_astrocytoma,     # WHO 2021 class 1 one-hot
        who_oligodendro,     # WHO 2021 class 2 one-hot
        who_glioblastoma,    # WHO 2021 class 3 one-hot
    ]

    WHO 2021 mapping:
        class 1 = Astrocytoma, IDH-mutant
        class 2 = Oligodendroglioma, IDH-mutant and 1p/19q-codeleted
        class 3 = Glioblastoma, IDH-wildtype
    """
    if case["age"] is None:
        age_z = MISSING_CODE
    else:
        age_z = (float(case["age"]) - stats["age_mean"]) / stats["age_std"]

    if case["kps"] is None:
        kps_z = MISSING_CODE
    else:
        kps_z = (float(case["kps"]) - stats["kps_mean"]) / stats["kps_std"]

    if case["ki67"] is None:
        ki67_z = MISSING_CODE
    else:
        ki67_z = (float(case["ki67"]) - stats["ki67_mean"]) / stats["ki67_std"]

    who2021 = np.asarray(case["who2021"], dtype=np.float32).reshape(3)

    clinical = np.asarray(
        [
            float(case["sex"]),
            float(age_z),
            float(kps_z),
            float(case["resection"]),
            float(case["radiotherapy"]),
            float(case["chemotherapy"]),
            float(ki67_z),
            float(who2021[0]),
            float(who2021[1]),
            float(who2021[2]),
        ],
        dtype=np.float32,
    )

    if clinical.shape[0] != len(CLINICAL_FEATURE_NAMES):
        raise RuntimeError(
            f"Clinical vector length mismatch: "
            f"{clinical.shape[0]} vs {len(CLINICAL_FEATURE_NAMES)}"
        )

    return clinical


# =========================================================
# 9. Patch / crop / augmentation
# =========================================================
def _normalize_patch_size(
    patch_size: Optional[Union[int, Sequence[int]]]
) -> Optional[Tuple[int, int, int]]:
    if patch_size is None:
        return None
    if isinstance(patch_size, int):
        return (patch_size, patch_size, patch_size)
    if len(patch_size) == 1:
        p = int(patch_size[0])
        return (p, p, p)
    if len(patch_size) != 3:
        raise ValueError(
            f"patch_size must be int or length-3 sequence, got {patch_size}"
        )
    return tuple(int(x) for x in patch_size)


def pad_to_patch_size(
    image: np.ndarray, seg: np.ndarray, patch_size: Tuple[int, int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """image [C,D,H,W], seg [D,H,W]."""
    _, d, h, w = image.shape
    pd_, ph, pw = patch_size

    pad_d = max(pd_ - d, 0)
    pad_h = max(ph - h, 0)
    pad_w = max(pw - w, 0)

    if pad_d == 0 and pad_h == 0 and pad_w == 0:
        return image, seg

    db, hb, wb = pad_d // 2, pad_h // 2, pad_w // 2
    da, ha, wa = pad_d - db, pad_h - hb, pad_w - wb

    image = np.pad(
        image,
        ((0, 0), (db, da), (hb, ha), (wb, wa)),
        mode="constant",
        constant_values=0,
    )
    seg = np.pad(
        seg, ((db, da), (hb, ha), (wb, wa)), mode="constant", constant_values=0
    )
    return image, seg


def random_crop_3d(
    image: np.ndarray,
    seg: np.ndarray,
    patch_size: Tuple[int, int, int],
    foreground_prob: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    image, seg = pad_to_patch_size(image, seg, patch_size)

    _, d, h, w = image.shape
    pd_, ph, pw = patch_size
    max_d, max_h, max_w = d - pd_, h - ph, w - pw

    use_foreground = np.random.rand() < foreground_prob and np.any(seg > 0)

    if use_foreground:
        tumor_voxels = np.argwhere(seg > 0)
        cd, ch, cw = tumor_voxels[np.random.randint(len(tumor_voxels))]
        sd = int(np.clip(cd - pd_ // 2, 0, max_d))
        sh = int(np.clip(ch - ph // 2, 0, max_h))
        sw = int(np.clip(cw - pw // 2, 0, max_w))
    else:
        sd = np.random.randint(0, max_d + 1) if max_d > 0 else 0
        sh = np.random.randint(0, max_h + 1) if max_h > 0 else 0
        sw = np.random.randint(0, max_w + 1) if max_w > 0 else 0

    return (
        image[:, sd : sd + pd_, sh : sh + ph, sw : sw + pw],
        seg[sd : sd + pd_, sh : sh + ph, sw : sw + pw],
    )


def center_crop_3d(
    image: np.ndarray, seg: np.ndarray, patch_size: Tuple[int, int, int]
) -> Tuple[np.ndarray, np.ndarray]:
    image, seg = pad_to_patch_size(image, seg, patch_size)

    _, d, h, w = image.shape
    pd_, ph, pw = patch_size
    sd = max((d - pd_) // 2, 0)
    sh = max((h - ph) // 2, 0)
    sw = max((w - pw) // 2, 0)

    return (
        image[:, sd : sd + pd_, sh : sh + ph, sw : sw + pw],
        seg[sd : sd + pd_, sh : sh + ph, sw : sw + pw],
    )


def random_flip_3d(image: np.ndarray, seg: np.ndarray, p: float = 0.5):
    """Synchronized random flip for image and segmentation."""
    for axis in [1, 2, 3]:
        if np.random.rand() < p:
            image = np.flip(image, axis=axis).copy()
            seg = np.flip(seg, axis=axis - 1).copy()
    return image, seg


def random_intensity_shift_scale(image: np.ndarray, p: float = 0.3):
    """Mild intensity augmentation on each modality's non-zero region."""
    if np.random.rand() >= p:
        return image

    out = image.copy()
    for c in range(out.shape[0]):
        mask = out[c] != 0
        if np.any(mask):
            scale = np.random.uniform(0.9, 1.1)
            shift = np.random.uniform(-0.1, 0.1)
            out[c][mask] = out[c][mask] * scale + shift

    return out.astype(np.float32, copy=False)


# =========================================================
# 10. Dataset
# =========================================================
class ZZUSegSurvDataset(Dataset):
    """
    One dataset for BOTH segmentation and prognosis.

    Return:
        image: Tensor [4, D, H, W]
        target: dict
            seg                 LongTensor [D,H,W], classes 0/1/2
            clinical            FloatTensor [10]
            survival_days       scalar float tensor
            survival_days_norm  scalar float tensor
            os_months           scalar float tensor
            death               scalar float tensor, 1=event, 0=censored
            has_survival        scalar float tensor, always 1
            case_id             str
    """

    def __init__(
        self,
        cases: List[dict],
        stats: Dict[str, float],
        patch_size: Optional[Union[int, Sequence[int]]] = (128, 128, 128),
        mode: str = "train",
        foreground_prob: float = 0.8,
        augment: bool = True,
        modality_order: Sequence[str] = DEFAULT_MODALITY_ORDER,
    ):
        self.cases = list(cases)
        self.stats = dict(stats)
        self.patch_size = _normalize_patch_size(patch_size)
        self.mode = str(mode).lower()
        self.foreground_prob = float(foreground_prob)
        self.augment = bool(augment) and self.mode == "train"
        self.modality_order = tuple(modality_order)

        valid_modalities = {"flair", "t1", "t1ce", "t2"}
        if (
            set(self.modality_order) != valid_modalities
            or len(self.modality_order) != 4
        ):
            raise ValueError(
                f"modality_order must contain exactly {sorted(valid_modalities)}, got {self.modality_order}"
            )

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx: int):
        case = self.cases[idx]

        # -------------------------------------------------
        # 1) Load the same 4 MRI modalities as segmentation
        # -------------------------------------------------
        modalities = []
        raw_shape = None

        for m in self.modality_order:
            img = load_nii(case[m])
            if raw_shape is None:
                raw_shape = img.shape
            elif img.shape != raw_shape:
                raise ValueError(
                    f"[{case['case_id']}] modality shape mismatch: "
                    f"expected {raw_shape}, {m}={img.shape}"
                )

            img = zscore_normalize_nonzero(img)
            modalities.append(img)

        image = np.stack(modalities, axis=0)  # [C,H,W,D]

        # -------------------------------------------------
        # 2) Clean physician-drawn WT/TC with brain mask, then build seg
        # -------------------------------------------------
        wt = load_nii(case["wt"])
        tc = load_nii(case["tc"])
        brain_mask = load_nii(case["brain_mask"])

        if (
            wt.shape != raw_shape
            or tc.shape != raw_shape
            or brain_mask.shape != raw_shape
        ):
            raise ValueError(
                f"[{case['case_id']}] image/mask shape mismatch: "
                f"image={raw_shape}, WT={wt.shape}, TC={tc.shape}, "
                f"brain_mask={brain_mask.shape}"
            )

        # The manually drawn WT can contain coarse voxels outside the brain.
        # Remove every label voxel outside brain_mask BEFORE crop/augmentation.
        brain_mask_bin = brain_mask > 0
        wt = np.logical_and(wt > 0, brain_mask_bin).astype(np.uint8)

        # TC is masked as well so no tumor label can survive outside brain_mask.
        # We do NOT alter the MRI intensities here; only the segmentation labels
        # are cleaned, preserving the original image preprocessing pipeline.
        tc = np.logical_and(tc > 0, brain_mask_bin).astype(np.uint8)

        seg = build_wt_tc_seg(wt, tc)

        # nibabel [H,W,D] -> PyTorch [D,H,W]
        image = np.transpose(image, (0, 3, 1, 2)).astype(np.float32, copy=False)
        seg = np.transpose(seg, (2, 0, 1)).astype(np.int64, copy=False)

        # -------------------------------------------------
        # 3) EXACT SAME crop logic for segmentation/survival
        # -------------------------------------------------
        if self.patch_size is not None:
            if self.mode == "train":
                image, seg = random_crop_3d(
                    image,
                    seg,
                    patch_size=self.patch_size,
                    foreground_prob=self.foreground_prob,
                )
            else:
                image, seg = center_crop_3d(image, seg, patch_size=self.patch_size)

        # -------------------------------------------------
        # 4) EXACT SAME augmentation for segmentation/survival
        # -------------------------------------------------
        if self.augment:
            image, seg = random_flip_3d(image, seg, p=0.5)
            image = random_intensity_shift_scale(image, p=0.3)

        # -------------------------------------------------
        # 5) Clinical + survival targets
        # -------------------------------------------------
        clinical = build_clinical_vector(case, self.stats)

        survival_days = float(case["survival_days"])
        survival_days_norm = (survival_days - self.stats["survival_mean"]) / self.stats[
            "survival_std"
        ]

        image = torch.from_numpy(image).float()
        seg = torch.from_numpy(seg).long()

        target = {
            "seg": seg,
            "clinical": torch.from_numpy(clinical).float(),
            "survival_days": torch.tensor(survival_days, dtype=torch.float32),
            "survival_days_norm": torch.tensor(survival_days_norm, dtype=torch.float32),
            "os_months": torch.tensor(float(case["os_months"]), dtype=torch.float32),
            "death": torch.tensor(float(case["death"]), dtype=torch.float32),
            "has_survival": torch.tensor(1.0, dtype=torch.float32),
            "case_id": case["case_id"],
        }

        return image, target


# =========================================================
# 11. Main dataloader builder
# =========================================================
def get_dataloaders(
    root: Union[str, Path],
    clinical_excel: Union[str, Path],
    sheet_name: Union[str, int] = "Sheet1",
    batch_size: int = 1,
    patch_size: Optional[Union[int, Sequence[int]]] = (128, 128, 128),
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: bool = True,
    foreground_prob: float = 0.8,
    augment: bool = True,
    split_csv_path: Optional[Union[str, Path]] = None,
    load_existing_split: bool = True,
    modality_order: Sequence[str] = DEFAULT_MODALITY_ORDER,
):
    """
    Build train / valid / test dataloaders.

    IMPORTANT DESIGN:
    - No only_survival_labeled parameter.
    - Every valid case has OS/death.
    - Segmentation and prognosis use the same ZZUSegSurvDataset.
    - If split_csv_path already exists, it is reloaded by default so stage-1
      segmentation and stage-2 survival use identical patient splits.

    Returns:
        train_loader, valid_loader, test_loader
    """
    all_cases = collect_cases(
        root=root,
        clinical_excel=clinical_excel,
        sheet_name=sheet_name,
        require_seg=True,
    )

    if (
        split_csv_path is not None
        and str(split_csv_path).strip() != ""
        and Path(split_csv_path).is_file()
        and load_existing_split
    ):
        train_cases, valid_cases, test_cases = load_split_csv(all_cases, split_csv_path)
    else:
        train_cases, valid_cases, test_cases = train_valid_test_split(
            cases=all_cases,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        save_split_csv(train_cases, valid_cases, test_cases, split_csv_path)

    stats = fit_train_statistics(train_cases)

    print("[ZZU Seg+Surv] Split")
    print(f"  Total cases: {len(all_cases)}")
    print(f"  Train:       {len(train_cases)}")
    print(f"  Valid:       {len(valid_cases)}")
    print(f"  Test:        {len(test_cases)}")
    print(
        f"  Train events/censored: {sum(int(c['death']) == 1 for c in train_cases)} / "
        f"{sum(int(c['death']) == 0 for c in train_cases)}"
    )
    print(
        f"  Valid events/censored: {sum(int(c['death']) == 1 for c in valid_cases)} / "
        f"{sum(int(c['death']) == 0 for c in valid_cases)}"
    )
    print(
        f"  Test events/censored:  {sum(int(c['death']) == 1 for c in test_cases)} / "
        f"{sum(int(c['death']) == 0 for c in test_cases)}"
    )
    print(f"  Clinical dim: {len(CLINICAL_FEATURE_NAMES)}")
    print(f"  Clinical order: {CLINICAL_FEATURE_NAMES}")
    print(f"  Modality order: {tuple(modality_order)}")
    print("  Seg classes: 0=background, 1=WT_without_TC, 2=TC")

    train_dataset = ZZUSegSurvDataset(
        train_cases,
        stats=stats,
        patch_size=patch_size,
        mode="train",
        foreground_prob=foreground_prob,
        augment=augment,
        modality_order=modality_order,
    )

    valid_dataset = ZZUSegSurvDataset(
        valid_cases,
        stats=stats,
        patch_size=patch_size,
        mode="valid",
        foreground_prob=foreground_prob,
        augment=False,
        modality_order=modality_order,
    )

    test_dataset = ZZUSegSurvDataset(
        test_cases,
        stats=stats,
        patch_size=patch_size,
        mode="test",
        foreground_prob=foreground_prob,
        augment=False,
        modality_order=modality_order,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    common_loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        persistent_workers=(num_workers > 0),
    )

    # Training keeps the user-specified batch size.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        **common_loader_kwargs,
    )

    # Validation / test are evaluated case-by-case so that Dice and
    # segmentation-preservation metrics correspond to individual patients.
    valid_loader = DataLoader(
        valid_dataset, batch_size=1, shuffle=False, **common_loader_kwargs
    )

    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, **common_loader_kwargs
    )

    return train_loader, valid_loader, test_loader


# =========================================================
# 12. Optional quick inspection
# =========================================================
def describe_batch(batch):
    """Small helper for debugging one batch."""
    image, target = batch
    print("image:", tuple(image.shape), image.dtype)
    print("seg:", tuple(target["seg"].shape), target["seg"].dtype)
    print("clinical:", tuple(target["clinical"].shape), target["clinical"].dtype)
    print("os_months:", target["os_months"])
    print("death:", target["death"])
    print("case_id:", target["case_id"])
