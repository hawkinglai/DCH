from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .generic import load_labels_by_stem, load_rep_by_stem


TAXONOMY_FILENAME = "imagenet_wordnet_taxonomy.json"  #add


def load_labels(data_root) -> tuple[np.ndarray, np.ndarray]:  #add
    return load_labels_by_stem(data_root, "imagenet")


def load_rep(rep_name, data_root) -> tuple[np.ndarray, np.ndarray]:  #add
    return load_rep_by_stem(rep_name, data_root, "imagenet")


def load_taxonomy(data_root) -> dict[str, np.ndarray]:  #add
    """Load the ImageNet WordNet depth-cut taxonomy parent array."""
    data_root = Path(data_root)
    path = data_root / "labels" / TAXONOMY_FILENAME
    taxonomy = json.loads(path.read_text())
    parent = _fine_to_super_parent_array(taxonomy, path)
    level = str(taxonomy.get("taxonomy_name", "imagenet_wordnet"))
    return {level: parent}


def _fine_to_super_parent_array(taxonomy: dict, path: Path) -> np.ndarray:  #add
    fine_to_super = taxonomy.get("fine_to_super")
    if not isinstance(fine_to_super, dict):
        raise ValueError(f"ImageNet taxonomy JSON is missing fine_to_super mapping: {path}")

    num_fine = int(taxonomy.get("num_fine_classes", len(fine_to_super)))
    parent = np.empty(num_fine, dtype=np.int64)
    missing = []
    for fine_id in range(num_fine):
        value = fine_to_super.get(str(fine_id), fine_to_super.get(fine_id))
        if value is None:
            missing.append(fine_id)
        else:
            parent[fine_id] = int(value)
    if missing:
        preview = ", ".join(str(v) for v in missing[:10])
        raise ValueError(f"ImageNet taxonomy is missing {len(missing)} fine ids, including: {preview}")

    return parent
