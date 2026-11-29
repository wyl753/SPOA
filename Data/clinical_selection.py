"""Group-wise clinical ablations for the existing SPOA survival loaders.

The loaders keep their original normalization, missing-value handling and cohort.
This module selects complete encoded groups when a batch is collated.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch
from torch.utils.data._utils.collate import default_collate


SCHEMAS = {
    "BraTS": {
        "columns": ("age_z", "eor_gtr", "eor_str", "eor_unknown"),
        "groups": {"age": (0,), "eor": (1, 2, 3)},
        "aliases": {"age_z": "age", "resection": "eor"},
    },
    "UCSF": {
        "columns": (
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
        ),
        "groups": {
            "age": (0,),
            "sex": (1,),
            "grade": (2,),
            "diagnosis": (3,),
            "mgmt": (4,),
            "mgmt_index": (5,),
            "idh": (6, 7),
            "1p19q": (8, 9),
            "eor": (10,),
        },
        "aliases": {
            "age_z": "age",
            "who_grade": "grade",
            "mgmt_status": "mgmt",
            "mgmt_index_z": "mgmt_index",
            "1p/19q": "1p19q",
            "resection": "eor",
        },
    },
    "ZZU": {
        "columns": (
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
        ),
        "groups": {
            "sex": (0,),
            "age": (1,),
            "kps": (2,),
            "resection": (3,),
            "radiotherapy": (4,),
            "chemotherapy": (5,),
            "ki67": (6,),
            "who2021": (7, 8, 9),
        },
        "aliases": {
            "age_z": "age",
            "kps_z": "kps",
            "ki67_z": "ki67",
            "eor": "resection",
        },
    },
}


def _tokens(value):
    if value is None:
        return ["all"]
    if isinstance(value, str):
        value = [value]
    return [
        part.strip().lower()
        for item in value
        for part in str(item).replace(",", " ").split()
        if part.strip()
    ]


def catalog():
    return {
        name: {
            "full_clinical_dim": len(schema["columns"]),
            "available_groups": {
                group: [schema["columns"][i] for i in ids]
                for group, ids in schema["groups"].items()
            },
        }
        for name, schema in SCHEMAS.items()
    }


@dataclass(frozen=True)
class ClinicalSelection:
    dataset: str
    groups: tuple
    columns: tuple
    indices: tuple
    source_columns: tuple

    @property
    def dim(self):
        return len(self.columns)

    @property
    def is_all(self):
        return self.columns == self.source_columns

    @property
    def schema_hash(self):
        # Column identity and order matter even when input dimensions are equal.
        content = dict(
            dataset=self.dataset,
            groups=self.groups,
            columns=self.columns,
            source_columns=self.source_columns,
            encoding_version="current-4-11-10-v1",
        )
        return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()

    @property
    def tag(self):
        return f"clinical_{self.dim}d_{self.schema_hash[:10]}"

    def to_dict(self):
        return dict(
            dataset=self.dataset,
            groups=list(self.groups),
            encoded_columns=list(self.columns),
            source_columns=list(self.source_columns),
            source_indices=list(self.indices),
            source_dim=len(self.source_columns),
            clinical_dim=self.dim,
            is_all=self.is_all,
            schema_hash=self.schema_hash,
            tag=self.tag,
            clinical_branch_enabled=self.dim > 0,
        )

    def select(self, tensor):
        if (
            not torch.is_tensor(tensor)
            or tensor.ndim < 1
            or tensor.shape[-1] != len(self.source_columns)
        ):
            shape = (
                tuple(tensor.shape)
                if torch.is_tensor(tensor)
                else type(tensor).__name__
            )
            raise ValueError(
                f"{self.dataset} original clinical tensor must end in "
                f"{len(self.source_columns)} columns, got {shape}"
            )
        if self.is_all:
            return tensor
        index = torch.tensor(self.indices, dtype=torch.long, device=tensor.device)
        return tensor.index_select(-1, index)


def resolve_selection(dataset, value="all"):
    if dataset not in SCHEMAS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    schema = SCHEMAS[dataset]
    requested = _tokens(value)
    if not requested:
        raise ValueError(
            "Clinical feature list is empty; use 'none' to disable the clinical branch"
        )
    if requested in (["all"], ["auto"]):
        groups = tuple(schema["groups"])
    elif requested == ["none"]:
        groups = ()
    else:
        requested = [schema["aliases"].get(v, v) for v in requested]
        if len(set(requested)) != len(requested):
            raise ValueError("Duplicate clinical group (including aliases)")
        unknown = set(requested) - schema["groups"].keys()
        if unknown:
            raise ValueError(
                f"Unknown {dataset} clinical groups {sorted(unknown)}. Available: "
                f"{', '.join(schema['groups'])}; use all/none alone. OS/death are labels."
            )
        # Canonical source order means age,eor and eor,age have the same schema.
        groups = tuple(g for g in schema["groups"] if g in requested)
    indices = tuple(i for group in groups for i in schema["groups"][group])
    columns = tuple(schema["columns"][i] for i in indices)
    return ClinicalSelection(
        dataset, groups, columns, indices, tuple(schema["columns"])
    )


class ClinicalSelectionCollator:
    """Picklable for Windows workers; preserves cases/labels/sampling and image data."""

    def __init__(self, selection, base_collate=default_collate):
        self.selection = selection
        self.base_collate = base_collate

    def __call__(self, samples):
        image, target = self.base_collate(samples)
        if not isinstance(target, dict) or "clinical" not in target:
            raise ValueError(
                "Clinical selection requires target['clinical'] from the existing loader"
            )
        target = dict(target)
        target["clinical"] = self.selection.select(target["clinical"])
        return image, target


def selection_from_args(args):
    active = getattr(args, "clinical_features", None)
    if active is None or _tokens(active) == ["auto"]:
        active = getattr(args, f"{args.dataset.lower()}_clinical_features", ["all"])
    return resolve_selection(args.dataset, active)


def configure_clinical_args(args):
    # Validate all three per-dataset configurations, including inactive ones.
    for dataset in SCHEMAS:
        resolve_selection(
            dataset, getattr(args, f"{dataset.lower()}_clinical_features", ["all"])
        )
    selection = selection_from_args(args)
    requested_dim = getattr(args, "clinical_dim", None)
    if requested_dim is not None and requested_dim != selection.dim:
        raise ValueError(
            f"Selected clinical groups {selection.groups} expand to {selection.dim} columns; "
            f"--clinical-dim={requested_dim} disagrees. Omit --clinical-dim for automatic sizing."
        )
    args.clinical_dim = selection.dim
    args.clinical_selection = selection.to_dict()
    return selection


def attach_selection(model, selection):
    model.clinical_selection = selection.to_dict()


def check_checkpoint_selection(checkpoint, model):
    desired = getattr(model, "clinical_selection", None)
    if desired is None:
        raise ValueError(
            "Attach the resolved clinical schema before loading survival weights"
        )
    old_args = checkpoint.get("args", {})
    saved = checkpoint.get("clinical_selection") or old_args.get("clinical_selection")
    if saved is None:
        # Historical checkpoints can only be interpreted as their original full schema.
        dataset = old_args.get("dataset")
        if dataset not in SCHEMAS:
            raise ValueError(
                "Legacy survival checkpoint lacks a verifiable dataset/clinical schema"
            )
        legacy = resolve_selection(dataset, "all")
        if old_args.get("clinical_dim") != legacy.dim or not desired["is_all"]:
            raise ValueError(
                "Legacy checkpoint has no feature-selection metadata; only the original full schema is compatible"
            )
        saved = legacy.to_dict()
    if saved.get("schema_hash") != desired["schema_hash"]:
        raise ValueError(
            "Clinical schema mismatch: checkpoint fields/order differ from selected fields, "
            "even if their channel counts happen to be equal. Start a separate ablation run."
        )
