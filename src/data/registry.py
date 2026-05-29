from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import cifar, imagenet, inat21  #update


def _load_cifar100_taxonomy(_data_root: Path) -> dict[str, np.ndarray]:
    return {"coarse": cifar.CIFAR100_FINE_TO_COARSE}


def _load_empty_taxonomy(_data_root: Path) -> dict[str, np.ndarray]:
    return {}


# def _load_imagenet_labels(data_root):
#     return load_labels_by_stem(data_root, "imagenet")
#
#
# def _load_imagenet_rep(rep_name, data_root):
#     return load_rep_by_stem(rep_name, data_root, "imagenet")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_classes: int
    default_k_grid: tuple[int, ...]
    load_labels: Callable[[Path], tuple[np.ndarray, np.ndarray]]
    load_rep: Callable[[str, Path], tuple[np.ndarray, np.ndarray]]
    load_taxonomy: Callable[[Path], dict[str, np.ndarray]] = _load_empty_taxonomy

    # leaf_parent: np.ndarray | None = None
    #
    # def taxonomy_eval_labels(self, y_leaf: np.ndarray) -> np.ndarray | None:
    #     if self.leaf_parent is None:
    #         return None
    #     y_leaf = np.asarray(y_leaf, dtype=np.int64).reshape(-1)
    #     return np.asarray(self.leaf_parent, dtype=np.int64)[y_leaf]

    def taxonomy_parent_arrays(self, data_root) -> dict[str, np.ndarray]:
        parents_by_level = self.load_taxonomy(data_root)
        out = {}
        for level, parent in parents_by_level.items():
            key = str(level)
            val = np.asarray(parent, dtype=np.int64).reshape(-1)
            out[key] = val
        return out

    def taxonomy_eval_labels_by_level(
        self,
        y_leaf: np.ndarray,
        data_root,
    ) -> dict[str, np.ndarray]:
        """Return per-sample taxonomy labels for every available taxonomy level."""
        y_leaf = np.asarray(y_leaf, dtype=np.int64).reshape(-1)
        labels_by_level = {}
        for level, parent in self.taxonomy_parent_arrays(data_root).items():
            if parent.shape != (self.num_classes,):
                raise ValueError(
                    f"[{self.name}]: invalid taxonomy parent array for level "
                    f"{level!r}: expected shape ({self.num_classes},), got {parent.shape}"
                )
            labels_by_level[level] = parent[y_leaf]
        return labels_by_level


_DATASETS = {
    "cifar100": DatasetSpec(
        name="cifar100",
        num_classes=100,
        default_k_grid=(2, 4, 8, 16, 20, 50, 100),
        load_labels=cifar.load_labels,
        load_rep=cifar.load_rep,
        load_taxonomy=_load_cifar100_taxonomy,
    ),
    "imagenet": DatasetSpec(
        name="imagenet",
        num_classes=1000,
        # default_k_grid=(2, 4, 8, 16, 32, 64, 128, 256, 512, 1000),
        default_k_grid=(2, 4, 8, 14, 16, 20, 32, 50, 64, 100, 128, 256, 512, 1000),  #update
        # load_labels=_load_imagenet_labels,
        load_labels=imagenet.load_labels,  #update
        # load_rep=_load_imagenet_rep,
        load_rep=imagenet.load_rep,  #update
        # load_taxonomy=_load_empty_taxonomy,
        load_taxonomy=imagenet.load_taxonomy,  #update
    ),
    "inat21": DatasetSpec(
        name="inat21",
        num_classes=1103,
        default_k_grid=(3, 13, 51, 273, 1103),
        load_labels=inat21.load_labels,
        load_rep=inat21.load_rep,
        load_taxonomy=inat21.load_taxonomy,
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
