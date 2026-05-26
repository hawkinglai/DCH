from __future__ import annotations

from pathlib import Path

import numpy as np


def load_labels_by_stem(data_root, stem: str, *, label_stem: str | None = None):
    return load_labels_by_stems(data_root, [label_stem or stem])


def load_labels_by_stems(data_root, stems, *, dtype=np.int64, suffixes: tuple[str, ...] | None = None):
    return load_npy_pair(data_root, stems, dtype=dtype, subdir="labels", suffixes=suffixes)


def load_rep_by_stem(rep_name, data_root, stem: str, *, rep_stem: str | None = None):
    return load_rep_by_stems(rep_name, data_root, [rep_stem or stem])


def load_rep_by_stems(rep_name, data_root, stems, *, aliases: dict[str, tuple[str, ...]] | None = None):
    data_root = Path(data_root)
    train_paths = []
    val_paths = []
    for rep in expand_aliases(str(rep_name), aliases):
        for stem in stems:
            train_paths.extend([
                data_root / "representations" / rep / f"{stem}_train.npy",
                data_root / rep / f"{stem}_train.npy",
            ])
            val_paths.extend([
                data_root / "representations" / rep / f"{stem}_val.npy",
                data_root / rep / f"{stem}_val.npy",
            ])
    train = np.load(first_existing(*train_paths)).astype(np.float32, copy=False)
    val = np.load(first_existing(*val_paths)).astype(np.float32, copy=False)
    return train, val


def load_npy_pair(
    data_root,
    stems,
    *,
    dtype=None,
    subdir: str | None = None,
    suffixes: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load train/val .npy arrays using standard dataset stem conventions."""
    data_root = Path(data_root)
    suffixes = suffixes or ("{split}.npy", "{split}_labels.npy")
    train_paths = split_paths(data_root, stems, "train", subdir=subdir, suffixes=suffixes)
    val_paths = split_paths(data_root, stems, "val", subdir=subdir, suffixes=suffixes)
    train = np.asarray(np.load(first_existing(*train_paths))).reshape(-1)
    val = np.asarray(np.load(first_existing(*val_paths))).reshape(-1)
    if dtype is not None:
        train = train.astype(dtype, copy=False)
        val = val.astype(dtype, copy=False)
    return train, val


def split_paths(
    data_root: Path,
    stems,
    split: str,
    *,
    subdir: str | None = None,
    suffixes: tuple[str, ...],
) -> list[Path]:
    paths = []
    roots = [data_root / subdir, data_root] if subdir else [data_root]
    for stem in stems:
        for root in roots:
            for suffix in suffixes:
                paths.append(root / f"{stem}_{suffix.format(split=split)}")
    return paths


def compact_labels(y_train_raw: np.ndarray, y_val_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode arbitrary hashable labels into stable compact integer ids."""
    y_train_raw = np.asarray(y_train_raw).reshape(-1)
    y_val_raw = np.asarray(y_val_raw).reshape(-1)
    labels = np.unique(np.concatenate([y_train_raw, y_val_raw]))
    label_to_id = {label: idx for idx, label in enumerate(labels.tolist())}
    y_train = np.fromiter((label_to_id[label] for label in y_train_raw), dtype=np.int64, count=len(y_train_raw))
    y_val = np.fromiter((label_to_id[label] for label in y_val_raw), dtype=np.int64, count=len(y_val_raw))
    return y_train, y_val, labels


def encode_taxonomy_levels(
    leaf_labels: np.ndarray,
    records: dict,
    levels: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Encode multiple leaf-to-parent taxonomy levels as integer parent arrays."""
    leaf_labels = np.asarray(leaf_labels).reshape(-1)
    level_parents: dict[str, np.ndarray] = {}
    for level in levels:
        values = []
        missing = []
        for leaf in leaf_labels:
            key = str(leaf.item() if hasattr(leaf, "item") else leaf)
            record = records.get(key)
            if record is None or level not in record:
                missing.append(key)
            else:
                values.append(str(record[level]))
        if missing:
            preview = ", ".join(missing[:10])
            raise ValueError(f"taxonomy is missing {level!r} for labels: {preview}")
        _, encoded = np.unique(np.asarray(values, dtype=object), return_inverse=True)
        level_parents[level] = encoded.astype(np.int64, copy=False)
    return level_parents


def expand_aliases(name: str, aliases: dict[str, tuple[str, ...]] | None = None) -> tuple[str, ...]:
    candidates = [name]
    if aliases is not None:
        candidates.extend(aliases.get(name, ()))
    out = []
    for candidate in candidates:
        if candidate not in out:
            out.append(candidate)
    return tuple(out)


def first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    joined = ", ".join(str(path) for path in paths)
    raise FileNotFoundError(f"none of these dataset files exist: {joined}")


_first_existing = first_existing
