"""Split helpers for confirmatory P-CFH experiments."""

from __future__ import annotations

import numpy as np


def stratified_train_dev_split(
    labels: np.ndarray,
    *,
    dev_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(seed)
    fit_parts = []
    dev_parts = []
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        shuffled = idx.copy()
        rng.shuffle(shuffled)
        n_dev = int(round(len(idx) * float(dev_fraction)))
        n_dev = min(max(n_dev, 1), len(idx) - 1)
        dev_parts.append(np.sort(shuffled[:n_dev]))
        fit_parts.append(np.sort(shuffled[n_dev:]))
    fit_idx = np.sort(np.concatenate(fit_parts)).astype(np.int64)
    dev_idx = np.sort(np.concatenate(dev_parts)).astype(np.int64)
    return fit_idx, dev_idx


def stratified_kfold_indices(labels: np.ndarray, *, n_splits: int = 5, seed: int = 0) -> list[np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(int(n_splits))]
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        shuffled = idx.copy()
        rng.shuffle(shuffled)
        for pos, value in enumerate(shuffled):
            folds[pos % int(n_splits)].append(int(value))
    return [np.array(sorted(fold), dtype=np.int64) for fold in folds]


__all__ = ["stratified_kfold_indices", "stratified_train_dev_split"]

