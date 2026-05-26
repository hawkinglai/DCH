from __future__ import annotations

from pathlib import Path

import numpy as np


def load_labels_by_stem(data_root, stem: str, *, label_stem: str | None = None):
    return load_labels_by_stems(data_root, [label_stem or stem])


def load_labels_by_stems(data_root, stems):
    data_root = Path(data_root)
    train_paths = []
    val_paths = []
    for stem in stems:
        train_paths.extend([
            data_root / "labels" / f"{stem}_train.npy",
            data_root / f"{stem}_train.npy",
            data_root / "labels" / f"{stem}_train_labels.npy",
            data_root / f"{stem}_train_labels.npy",
        ])
        val_paths.extend([
            data_root / "labels" / f"{stem}_val.npy",
            data_root / f"{stem}_val.npy",
            data_root / "labels" / f"{stem}_val_labels.npy",
            data_root / f"{stem}_val_labels.npy",
        ])
    train_path = _first_existing(*train_paths)
    val_path = _first_existing(*val_paths)
    y_train = np.load(train_path).astype(np.int64).reshape(-1)
    y_val = np.load(val_path).astype(np.int64).reshape(-1)
    return y_train, y_val


def load_rep_by_stem(rep_name, data_root, stem: str, *, rep_stem: str | None = None):
    return load_rep_by_stems(rep_name, data_root, [rep_stem or stem])


def load_rep_by_stems(rep_name, data_root, stems):
    data_root = Path(data_root)
    train_paths = []
    val_paths = []
    for stem in stems:
        train_paths.extend([
            data_root / "representations" / rep_name / f"{stem}_train.npy",
            data_root / rep_name / f"{stem}_train.npy",
        ])
        val_paths.extend([
            data_root / "representations" / rep_name / f"{stem}_val.npy",
            data_root / rep_name / f"{stem}_val.npy",
        ])
    train = np.load(_first_existing(*train_paths)).astype(np.float32, copy=False)
    val = np.load(_first_existing(*val_paths)).astype(np.float32, copy=False)
    return train, val


def _first_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    joined = ", ".join(str(path) for path in paths)
    raise FileNotFoundError(f"none of these dataset files exist: {joined}")
