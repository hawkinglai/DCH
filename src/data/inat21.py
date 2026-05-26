from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .generic import compact_labels, encode_taxonomy_levels, first_existing, load_npy_pair, load_rep_by_stems


TAXONOMY_LEVELS = ("order", "class", "phylum", "kingdom")
FAMILY_LABEL_STEMS = ("inat21_family",)
FEATURE_STEMS = ("inat21_family", "inat21")
CLIP_REP_ALIASES = {
    "clip": ("clipvitL14", "clip_nouse"),
    "clip_nouse": ("clipvitL14", "clip"),
    "clipvitL14": ("clip", "clip_nouse"),
}


def load_labels(data_root) -> tuple[np.ndarray, np.ndarray]:
    """Load iNat21 family labels and encode family names as compact integers.

    The extracted iNat21 labels are family-name strings, e.g. ``"Lumbricidae"``.
    Cache construction needs integer class ids, so this adapter provides a
    deterministic family-to-id encoding shared by train and validation splits.
    """
    y_train_raw, y_val_raw = load_family_labels(data_root)
    y_train, y_val, _ = encode_family_labels(y_train_raw, y_val_raw)
    return y_train, y_val


def load_family_labels(data_root) -> tuple[np.ndarray, np.ndarray]:
    """Load raw string family labels for train and validation splits."""
    y_train, y_val = load_npy_pair(
        data_root,
        FAMILY_LABEL_STEMS,
        dtype=str,
        subdir="labels",
        suffixes=("{split}_labels.npy",),
    )
    return y_train.astype(str, copy=False), y_val.astype(str, copy=False)


def encode_family_labels(
    y_train_raw: np.ndarray,
    y_val_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode raw family labels with a stable lexicographic vocabulary."""
    return compact_labels(
        np.asarray(y_train_raw).astype(str, copy=False),
        np.asarray(y_val_raw).astype(str, copy=False),
    )


def load_taxonomy(data_root, family_labels: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return family-id to taxonomy-level parent arrays.

    The returned arrays have shape ``(num_families,)`` and are aligned with the
    compact family ids produced by :func:`encode_family_labels`.
    """
    if family_labels is None:
        y_train_raw, y_val_raw = load_family_labels(data_root)
        _, _, family_labels = encode_family_labels(y_train_raw, y_val_raw)
    family_labels = np.asarray(family_labels).astype(str, copy=False).reshape(-1)
    records = _load_family_to_levels(data_root)
    return encode_taxonomy_levels(family_labels, records, TAXONOMY_LEVELS)


def load_rep(rep_name, data_root) -> tuple[np.ndarray, np.ndarray]:
    """Load iNat21 features, accepting historical CLIP directory aliases."""
    return load_rep_by_stems(rep_name, data_root, FEATURE_STEMS, aliases=CLIP_REP_ALIASES)


def _load_family_to_levels(data_root) -> dict[str, dict[str, str]]:
    data_root = Path(data_root)
    path = first_existing(
        data_root / "labels" / "inat21_family_taxonomy.json",
        data_root / "inat21_family_taxonomy.json",
    )
    data = json.loads(path.read_text())
    records = data.get("family_to_levels", data)
    if not isinstance(records, dict):
        raise ValueError(f"expected iNat21 family taxonomy mapping in {path}")
    return records
