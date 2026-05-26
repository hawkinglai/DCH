from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import cifar
from .generic import load_labels_by_stem, load_labels_by_stems, load_rep_by_stem, load_rep_by_stems


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    default_k_grid: tuple[int, ...]
    load_labels: Callable[[Path], tuple[np.ndarray, np.ndarray]]
    load_rep: Callable[[str, Path], tuple[np.ndarray, np.ndarray]]
    leaf_parent: np.ndarray | None = None

    def taxonomy_eval_labels(self, y_leaf: np.ndarray) -> np.ndarray | None:
        if self.leaf_parent is None:
            return None
        y_leaf = np.asarray(y_leaf, dtype=np.int64).reshape(-1)
        return np.asarray(self.leaf_parent, dtype=np.int64)[y_leaf]


def _load_imagenet_labels(data_root):
    return load_labels_by_stem(data_root, "imagenet")


def _load_imagenet_rep(rep_name, data_root):
    return load_rep_by_stem(rep_name, data_root, "imagenet")


def _load_inat21_labels(data_root):
    return load_labels_by_stems(data_root, ["inat21_family", "inat21"])


def _load_inat21_rep(rep_name, data_root):
    return load_rep_by_stems(rep_name, data_root, ["inat21_family", "inat21"])


_DATASETS = {
    "cifar100": DatasetSpec(
        name="cifar100",
        num_classes=100,
        default_k_grid=(2, 4, 8, 16, 20, 50, 100),
        load_labels=cifar.load_labels,
        load_rep=cifar.load_rep,
        leaf_parent=cifar.CIFAR100_FINE_TO_COARSE,
    ),
    "imagenet": DatasetSpec(
        name="imagenet",
        num_classes=1000,
        default_k_grid=(2, 4, 8, 16, 32, 64, 128, 256, 512, 1000),
        load_labels=_load_imagenet_labels,
        load_rep=_load_imagenet_rep,
    ),
    "inat21": DatasetSpec(
        name="inat21",
        num_classes=1103,
        default_k_grid=(2, 4, 8, 16, 32, 64, 128, 256, 512, 1103),
        load_labels=_load_inat21_labels,
        load_rep=_load_inat21_rep,
    ),
}


def available_datasets() -> tuple[str, ...]:
    return tuple(sorted(_DATASETS))


def get_dataset(name: str) -> DatasetSpec:
    try:
        return _DATASETS[name]
    except KeyError as exc:
        choices = ", ".join(available_datasets())
        raise ValueError(f"unknown dataset {name!r}; available datasets: {choices}") from exc
