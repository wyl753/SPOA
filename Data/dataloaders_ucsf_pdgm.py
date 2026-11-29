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
# UCSF-PDGM v3 dataloader
# =============================================================================
# Default user path:
#   datasets/UCSF-PDGM-v3
#
# The downloaded package may contain one extra nested directory:
#   datasets/UCSF-PDGM-v3\UCSF-PDGM-v3\
#       UCSF-PDGM-0004_nifti\
#       UCSF-PDGM-0005_nifti\
#       ...
#
# This loader automatically resolves that extra level.
#
# Baseline scans only:
#   *_FUxxx folders are excluded by default to guarantee patient-level
#   independence.
#
# Four conventional structural MRI channels:
#   FLAIR_bias / T1_bias / T1c_bias / T2_bias
# with automatic fallback to the corresponding non-bias file.
#
# Tumor segmentation:
#   *_tumor_segmentation.nii(.gz)
#
# Only subjects with valid OS + vital status are retained BEFORE splitting.
#
# Subjects with a BraTS mapping are retained by default.
# Eligibility still requires baseline images, segmentation and valid OS/event.
# =============================================================================


FILE_SUFFIXES = {
    "flair": ["FLAIR_bias.nii", "FLAIR_bias.nii.gz", "FLAIR.nii", "FLAIR.nii.gz"],
    "t1": ["T1_bias.nii", "T1_bias.nii.gz", "T1.nii", "T1.nii.gz"],
    "t1c": ["T1c_bias.nii", "T1c_bias.nii.gz", "T1c.nii", "T1c.nii.gz"],
    "t2": ["T2_bias.nii", "T2_bias.nii.gz", "T2.nii", "T2.nii.gz"],
    "seg": ["tumor_segmentation.nii", "tumor_segmentation.nii.gz"],
}


def normalize_case_id(x: Any) -> str:
    if pd.isna(x):
        return ""

    s = str(x).strip()

    if s.lower() in {"", "nan", "none", "null"}:
        return ""

    return s[:-2] if s.endswith(".0") else s


def is_missing(x: Any) -> bool:
    if pd.isna(x):
        return True

    return str(x).strip().lower() in {
        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a",
        "unknown",
        "-",
        "--",
    }


def normalize_column(x: Any) -> str:
    return re.sub(r"\s+", "", str(x)).lower()


def find_column(
    df: pd.DataFrame, aliases: Sequence[str], required: bool = True
) -> Optional[str]:
    normalized = [(normalize_column(col), col) for col in df.columns]

    for alias in aliases:
        if alias in df.columns:
            return alias

    for alias in aliases:
        a = normalize_column(alias)

        for c_norm, original in normalized:
            if c_norm == a:
                return original

    for alias in aliases:
        a = normalize_column(alias)

        matches = [original for c_norm, original in normalized if a in c_norm]

        if len(matches) == 1:
            return matches[0]

    if required:
        raise KeyError(
            f"Cannot resolve UCSF column "
            f"from aliases={list(aliases)}.\n"
            f"Existing columns="
            f"{list(df.columns)}"
        )

    return None


def resolve_image_root(root: str | Path) -> Path:
    root = Path(root)

    if not root.is_dir():
        raise FileNotFoundError(f"UCSF-PDGM root does not exist: " f"{root}")

    def has_case_folders(directory: Path) -> bool:
        return any(
            p.is_dir()
            and p.name.startswith("UCSF-PDGM-")
            and p.name.lower().endswith("_nifti")
            for p in directory.iterdir()
        )

    if has_case_folders(root):
        return root

    for child in root.iterdir():
        if child.is_dir() and has_case_folders(child):
            print("[UCSF-PDGM] Resolved nested " f"image root: {child}")
            return child

    raise FileNotFoundError(
        "Cannot find UCSF-PDGM *_nifti " f"case folders under: {root}"
    )


def resolve_metadata_csv(root: str | Path, metadata_csv: Optional[str]) -> Path:
    if metadata_csv:
        p = Path(metadata_csv)
        if not p.is_file():
            raise FileNotFoundError(f"UCSF metadata CSV not found: {p}")
        return p
    root = Path(root)
    image_root = resolve_image_root(root)
    # Search only dataset-local directories; never recurse into sibling datasets.
    candidates = sorted(
        {
            p
            for base in (root, image_root)
            for p in base.glob("*.csv")
            if "metadata" in p.name.lower() or "clinical" in p.name.lower()
        }
    )
    valid = []
    for p in candidates:
        try:
            columns = pd.read_csv(p, nrows=0)
            find_column(columns, ["ID", "PatientID", "Case ID", "case_id"])
            find_column(columns, ["OS", "Overall survival", "Overall survival days"])
            find_column(columns, ["1-dead 0-alive", "Death", "death", "vital status"])
            valid.append(p)
        except (ValueError, KeyError, pd.errors.ParserError, UnicodeError):
            continue
    if len(valid) != 1:
        raise RuntimeError(
            "Expected one dataset-local UCSF clinical table; "
            f"found {valid}. Specify --ucsf-metadata-csv."
        )
    print(f"[UCSF-PDGM] Auto-detected metadata CSV: {valid[0]}")
    return valid[0]


def parse_float(x: Any) -> float:
    if is_missing(x):
        return np.nan

    try:
        return float(str(x).strip().replace(",", ""))
    except Exception:
        match = re.search(r"[-+]?\d*\.?\d+", str(x))

        return float(match.group()) if match else np.nan


def parse_event(x: Any) -> Optional[int]:
    if is_missing(x):
        return None

    s = str(x).strip().lower()

    if s in {"1", "1.0", "dead", "death", "deceased", "yes", "true"}:
        return 1

    if s in {"0", "0.0", "alive", "living", "no", "false"}:
        return 0

    try:
        value = int(float(s))
        return value if value in {0, 1} else None
    except Exception:
        return None


def encode_sex(x: Any) -> np.ndarray:
    """One dimension: M=1, F=0; missing/unrecognized=-1."""
    s = str(x).strip().lower()
    value = 1 if s in {"m", "male"} else 0 if s in {"f", "female"} else -1
    return np.asarray([value], dtype=np.float32)


def encode_grade(x: Any) -> np.ndarray:
    """One dimension: WHO CNS grade 2/3/4; missing/unrecognized=0."""
    value = parse_float(x)
    return np.asarray([value if value in (2, 3, 4) else 0], dtype=np.float32)


def encode_diagnosis(x: Any) -> np.ndarray:
    """1 GBM IDH-wildtype; 2 astrocytoma IDH-mutant;
    3 astrocytoma IDH-wildtype; 4 oligodendroglioma; unknown=0.
    """
    s = str(x).strip().lower()
    value = 0
    if not is_missing(x):
        if "glioblastoma" in s:
            value = 1
        elif "oligodendroglioma" in s:
            value = 4
        elif "astrocytoma" in s:
            value = 3 if "wild" in s else 2
    return np.asarray([value], dtype=np.float32)


def encode_mgmt(x: Any) -> np.ndarray:
    """1 negative; 2 positive; 3 indeterminate; 4 unknown/missing."""
    s = str(x).strip().lower()
    value = 4
    if not is_missing(x):
        if "negative" in s or "unmethyl" in s:
            value = 1
        elif "positive" in s or "methyl" in s:
            value = 2
        elif "indeterminate" in s:
            value = 3
    return np.asarray([value], dtype=np.float32)


def encode_idh(x: Any) -> np.ndarray:
    # [wildtype, mutant]
    out = np.zeros(2, dtype=np.float32)

    if is_missing(x):
        return out

    s = str(x).strip().lower()

    if "wild" in s or s in {"wt", "wildtype", "wild-type"}:
        out[0] = 1.0
    else:
        out[1] = 1.0

    return out


def encode_1p19q(x: Any) -> np.ndarray:
    # [intact, codeleted]
    out = np.zeros(2, dtype=np.float32)

    if is_missing(x):
        return out

    s = str(x).strip().lower()

    if "intact" in s:
        out[0] = 1.0
    elif "co-deletion" in s or "codeletion" in s or "co deletion" in s:
        out[1] = 1.0

    return out


def encode_eor(x: Any) -> np.ndarray:
    """1 biopsy; 2 STR; 3 GTR; 4 unknown/missing."""
    s = str(x).strip().lower()
    value = 4
    if not is_missing(x):
        if "biopsy" in s:
            value = 1
        elif "subtotal" in s or s == "str":
            value = 2
        elif "gross total" in s or s == "gtr":
            value = 3
    return np.asarray([value], dtype=np.float32)


def find_brats_mapping_column(df: pd.DataFrame) -> Optional[str]:
    matches = []

    for column in df.columns:
        name = normalize_column(column)

        if "brats" in name and "id" in name:
            matches.append(column)

    if not matches:
        return None

    for column in matches:
        if "21" in normalize_column(column):
            return column

    return matches[0]


def load_metadata(
    metadata_csv: Path, exclude_brats_overlap: bool = False
) -> Dict[str, Dict[str, Any]]:
    df = pd.read_csv(metadata_csv)

    id_col = find_column(df, ["ID", "PatientID", "Case ID", "case_id"])
    sex_col = find_column(df, ["Sex"], required=False)
    age_col = find_column(df, ["Age at MRI", "Age"], required=False)
    grade_col = find_column(df, ["WHO CNS Grade", "WHO CNS grade"], required=False)
    diagnosis_col = find_column(
        df,
        ["Final pathologic diagnosis (WHO 2021)", "Final pathologic diagnosis"],
        required=False,
    )
    mgmt_col = find_column(df, ["MGMT status"], required=False)
    mgmt_index_col = find_column(df, ["MGMT index"], required=False)
    codel_col = find_column(df, ["1p/19q", "1p19q"], required=False)
    idh_col = find_column(df, ["IDH"], required=False)
    event_col = find_column(df, ["1-dead 0-alive", "Death", "death", "vital status"])
    os_col = find_column(df, ["OS", "Overall survival", "Overall survival days"])
    eor_col = find_column(df, ["EOR", "Extent of resection"], required=False)
    biopsy_col = find_column(df, ["Biopsy prior to imaging"], required=False)

    brats_col = find_brats_mapping_column(df)

    print("[UCSF-PDGM metadata columns]")
    for name, column in [
        ("ID", id_col),
        ("Sex", sex_col),
        ("Age", age_col),
        ("WHO grade", grade_col),
        ("Diagnosis", diagnosis_col),
        ("MGMT", mgmt_col),
        ("MGMT index", mgmt_index_col),
        ("1p/19q", codel_col),
        ("IDH", idh_col),
        ("Death", event_col),
        ("OS", os_col),
        ("EOR", eor_col),
        ("BraTS map", brats_col),
    ]:
        print(f"  {name:<14} -> " f"{column}")

    records: Dict[str, Dict[str, Any]] = {}

    bad_survival = 0
    overlap_count = 0

    for _, row in df.iterrows():
        case_id = normalize_case_id(row[id_col])

        if not case_id:
            continue

        if (
            exclude_brats_overlap
            and brats_col is not None
            and not is_missing(row[brats_col])
        ):
            overlap_count += 1
            continue

        os_days = parse_float(row[os_col])
        death = parse_event(row[event_col])

        if not np.isfinite(os_days) or os_days <= 0 or death not in {0, 1}:
            bad_survival += 1
            continue

        records[case_id] = {
            "case_id": case_id,
            "age": (parse_float(row[age_col]) if age_col is not None else np.nan),
            "sex": (row[sex_col] if sex_col is not None else np.nan),
            "grade": (row[grade_col] if grade_col is not None else np.nan),
            "diagnosis": (row[diagnosis_col] if diagnosis_col is not None else np.nan),
            "mgmt_status": (row[mgmt_col] if mgmt_col is not None else np.nan),
            "mgmt_index": (
                parse_float(row[mgmt_index_col])
                if mgmt_index_col is not None
                else np.nan
            ),
            "codel_1p19q": (row[codel_col] if codel_col is not None else np.nan),
            "idh": (row[idh_col] if idh_col is not None else np.nan),
            "eor": (row[eor_col] if eor_col is not None else np.nan),
            "biopsy_prior": (row[biopsy_col] if biopsy_col is not None else np.nan),
            "survival_days": float(os_days),
            "os_months": float(os_days) / 30.4375,
            "death": int(death),
            "has_survival": 1,
        }

    print("[UCSF-PDGM survival table]")
    print(f"  CSV:                   " f"{metadata_csv}")
    print(f"  Valid OS/event:        " f"{len(records)}")
    print(f"  Missing/invalid OS:    " f"{bad_survival}")

    if brats_col is not None:
        print(f"  BraTS overlap removed: " f"{overlap_count}")
    else:
        print("  BraTS overlap mapping: " "column not found")

    return records


def case_id_from_folder(folder: Path) -> str:
    name = folder.name

    if name.lower().endswith("_nifti"):
        return name[:-6]

    return name


def find_case_file(
    case_dir: Path, case_id: str, suffixes: Sequence[str]
) -> Optional[Path]:
    for suffix in suffixes:
        exact = case_dir / f"{case_id}_{suffix}"

        if exact.is_file():
            return exact

    for suffix in suffixes:
        matches = sorted(case_dir.glob(f"*_{suffix}"))

        if matches:
            return matches[0]

    return None


def collect_cases(
    root: str | Path,
    metadata_csv: Optional[str] = None,
    exclude_brats_overlap: bool = False,
    exclude_followup: bool = True,
) -> List[Dict[str, Any]]:
    input_root = Path(root)

    image_root = resolve_image_root(input_root)
    metadata_path = resolve_metadata_csv(input_root, metadata_csv)

    records = load_metadata(
        metadata_csv=metadata_path, exclude_brats_overlap=(exclude_brats_overlap)
    )

    cases: List[Dict[str, Any]] = []

    missing_files: List[str] = []
    followup_removed = 0

    for case_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        case_id = case_id_from_folder(case_dir)

        if exclude_followup and "_FU" in case_id.upper():
            followup_removed += 1
            continue

        if case_id not in records:
            continue

        files = {
            key: find_case_file(case_dir, case_id, FILE_SUFFIXES[key])
            for key in ["flair", "t1", "t1c", "t2", "seg"]
        }

        if any(value is None for value in files.values()):
            missing_files.append(case_id)
            continue

        case = dict(records[case_id])
        case.update(files)
        cases.append(case)

    print("[UCSF-PDGM case collection]")
    print(f"  Input root:         " f"{input_root}")
    print(f"  Image root:         " f"{image_root}")
    print(f"  Metadata eligible:  " f"{len(records)}")
    print(f"  Image+seg+survival: " f"{len(cases)}")
    print(f"  Follow-ups removed: " f"{followup_removed}")
    print(f"  Missing files:      " f"{len(missing_files)}")

    if missing_files:
        print(f"  First missing:      " f"{missing_files[:10]}")

    if not cases:
        raise RuntimeError(
            "No UCSF-PDGM subjects with "
            "4 structural MRI + segmentation "
            "+ valid survival were found."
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

    print(f"[UCSF-PDGM] Split CSV saved: " f"{p}")


def load_split_csv(
    cases: Sequence[Dict[str, Any]], split_csv_path: str | Path
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    p = Path(split_csv_path)
    df = pd.read_csv(p)

    required = {"case_id", "split"}

    if not required.issubset(df.columns):
        raise ValueError(f"{p} must contain " "case_id and split columns.")

    df["case_id"] = df["case_id"].map(normalize_case_id)

    df["split"] = (
        df["split"].astype(str).str.strip().str.lower().replace({"val": "valid"})
    )

    case_map = {case["case_id"]: case for case in cases}

    eligible = set(case_map)
    csv_ids = set(df["case_id"])

    missing = sorted(eligible - csv_ids)
    extra = sorted(csv_ids - eligible)

    if missing:
        raise ValueError(
            f"Existing UCSF split misses "
            f"{len(missing)} eligible subjects. "
            "Run with --rebuild-split.\n"
            f"First missing IDs: "
            f"{missing[:10]}"
        )

    if extra:
        print(
            f"[UCSF-PDGM] Split contains "
            f"{len(extra)} currently "
            "ineligible IDs; ignored."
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
        print("[UCSF-PDGM] Loading fixed " f"split: {p}")

        return load_split_csv(cases, p)

    rng = np.random.RandomState(seed)

    indices = np.arange(len(cases))
    rng.shuffle(indices)

    shuffled = [cases[i] for i in indices]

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

    # UCSF/BraTS convention:
    # 0 bg, 1 NCR, 2 ED, 4 ET.
    seg[seg == 4] = 3

    valid = np.isin(seg, [0, 1, 2, 3])

    if not np.all(valid):
        bad = np.unique(seg[~valid])

        raise ValueError("Unexpected UCSF segmentation " f"labels: {bad.tolist()}")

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


def training_continuous_stats(
    train_cases: Sequence[Dict[str, Any]], key: str
) -> Tuple[float, float]:
    values = np.asarray(
        [float(case[key]) for case in train_cases if np.isfinite(case[key])],
        dtype=float,
    )

    if len(values) == 0:
        return 0.0, 1.0

    mean = float(values.mean())
    std = float(values.std())

    return (mean, max(std, 1e-8))


def build_clinical_vector(
    case: Dict[str, Any],
    age_mean: float,
    age_std: float,
    mgmt_index_mean: float,
    mgmt_index_std: float,
) -> np.ndarray:
    """11-dimensional clinical vector, in order:
    age_z, sex(M=1/F=0), WHO grade(2/3/4), diagnosis(1..4),
    MGMT status(1..4), mgmt_index_z, IDH wildtype, IDH mutant,
    1p19q intact, 1p19q codeleted, EOR(1..4).
    Missing sex=-1; grade/diagnosis=0; MGMT/EOR=4.
    Continuous missing values become zero after training-set normalization.
    IDH and 1p19q retain their original two-dimensional encodings.
    """
    age = float(case["age"]) if np.isfinite(case["age"]) else age_mean

    age_z = (age - age_mean) / max(age_std, 1e-8)

    if np.isfinite(case["mgmt_index"]):
        mgmt_index_z = (float(case["mgmt_index"]) - mgmt_index_mean) / max(
            mgmt_index_std, 1e-8
        )
    else:
        mgmt_index_z = 0.0

    return np.concatenate(
        [
            np.asarray([age_z], dtype=np.float32),
            encode_sex(case["sex"]),
            encode_grade(case["grade"]),
            encode_diagnosis(case["diagnosis"]),
            encode_mgmt(case["mgmt_status"]),
            np.asarray([mgmt_index_z], dtype=np.float32),
            encode_idh(case["idh"]),
            encode_1p19q(case["codel_1p19q"]),
            encode_eor(case["eor"]),
        ],
        axis=0,
    ).astype(np.float32)


CLINICAL_FEATURE_NAMES = (
    "age_z",
    "sex",
    "who_grade",
    "diagnosis",
    "mgmt_status",
    "mgmt_index_z",
    "idh_wildtype",
    "idh_mutant",
    "1p19q_intact",
    "1p19q_codeleted",
    "eor",
)


class UCSFPDGMSurvivalOnlyDataset(Dataset):
    def __init__(
        self,
        cases: Sequence[Dict[str, Any]],
        mode: str,
        patch_size: Sequence[int],
        foreground_prob: float,
        augment: bool,
        age_mean: float,
        age_std: float,
        mgmt_index_mean: float,
        mgmt_index_std: float,
    ) -> None:
        self.cases = list(cases)
        self.mode = str(mode)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.foreground_prob = float(foreground_prob)
        self.augment = bool(augment and self.mode == "train")

        self.age_mean = float(age_mean)
        self.age_std = max(float(age_std), 1e-8)
        self.mgmt_index_mean = float(mgmt_index_mean)
        self.mgmt_index_std = max(float(mgmt_index_std), 1e-8)

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int):
        case = self.cases[idx]

        images = [
            normalize_nonzero_zscore(load_nii(case["flair"])),
            normalize_nonzero_zscore(load_nii(case["t1"])),
            normalize_nonzero_zscore(load_nii(case["t1c"])),
            normalize_nonzero_zscore(load_nii(case["t2"])),
        ]

        seg = remap_segmentation(load_nii(case["seg"]))

        shapes = {tuple(image.shape) for image in images}
        shapes.add(tuple(seg.shape))

        if len(shapes) != 1:
            raise ValueError(
                f"UCSF shape mismatch " f"for {case['case_id']}: " f"{shapes}"
            )

        # [C,X,Y,Z]
        image = np.stack(images, axis=0)

        # -> [C,D,H,W]
        image = np.transpose(image, (0, 3, 1, 2)).astype(np.float32, copy=False)

        # -> [D,H,W]
        seg = np.transpose(seg, (2, 0, 1)).astype(np.int64, copy=False)

        if self.mode == "train":
            image, seg = random_crop_3d(
                image,
                seg,
                patch_size=self.patch_size,
                foreground_prob=(self.foreground_prob),
            )
        # Validation/test retain the full volume for sliding-window inference.

        if self.augment:
            image, seg = random_flip_3d(image, seg, p=0.5)
            image = random_intensity_shift_scale(image, p=0.3)

        clinical = build_clinical_vector(
            case,
            age_mean=self.age_mean,
            age_std=self.age_std,
            mgmt_index_mean=(self.mgmt_index_mean),
            mgmt_index_std=(self.mgmt_index_std),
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
    metadata_csv: Optional[str] = None,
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
    split_csv_path: str = "./splits/UCSF-PDGM_survival_all_split.csv",
    load_existing_split: bool = True,
    force_rebuild_split: bool = False,
    exclude_brats_overlap: bool = False,
    exclude_followup: bool = True,
):
    ratio_sum = train_ratio + val_ratio + test_ratio

    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + " "test_ratio must equal 1.")

    all_cases = collect_cases(
        root=root,
        metadata_csv=metadata_csv,
        exclude_brats_overlap=(exclude_brats_overlap),
        exclude_followup=(exclude_followup),
    )

    (train_cases, val_cases, test_cases) = split_cases(
        cases=all_cases,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
        split_csv_path=split_csv_path,
        load_existing_split=(load_existing_split),
        force_rebuild_split=(force_rebuild_split),
    )

    age_mean, age_std = training_continuous_stats(train_cases, "age")

    (mgmt_index_mean, mgmt_index_std) = training_continuous_stats(
        train_cases, "mgmt_index"
    )

    print("[UCSF-PDGM survival-only split]")
    print(f"  Total:            " f"{len(all_cases)}")
    print(f"  Train:            " f"{len(train_cases)}")
    print(f"  Valid:            " f"{len(val_cases)}")
    print(f"  Test:             " f"{len(test_cases)}")
    print(f"  Age mean/std:     " f"{age_mean:.4f} / " f"{age_std:.4f}")
    print(f"  MGMT idx mean/std:" f" {mgmt_index_mean:.4f} / " f"{mgmt_index_std:.4f}")
    print("  Clinical dim:     11")

    train_dataset = UCSFPDGMSurvivalOnlyDataset(
        train_cases,
        mode="train",
        patch_size=patch_size,
        foreground_prob=(foreground_prob),
        augment=augment,
        age_mean=age_mean,
        age_std=age_std,
        mgmt_index_mean=(mgmt_index_mean),
        mgmt_index_std=(mgmt_index_std),
    )
    val_dataset = UCSFPDGMSurvivalOnlyDataset(
        val_cases,
        mode="valid",
        patch_size=patch_size,
        foreground_prob=(foreground_prob),
        augment=False,
        age_mean=age_mean,
        age_std=age_std,
        mgmt_index_mean=(mgmt_index_mean),
        mgmt_index_std=(mgmt_index_std),
    )
    test_dataset = UCSFPDGMSurvivalOnlyDataset(
        test_cases,
        mode="test",
        patch_size=patch_size,
        foreground_prob=(foreground_prob),
        augment=False,
        age_mean=age_mean,
        age_std=age_std,
        mgmt_index_mean=(mgmt_index_mean),
        mgmt_index_std=(mgmt_index_std),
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
