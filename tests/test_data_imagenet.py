import json

import numpy as np
import pytest

from data import imagenet
from data.registry import get_dataset


def test_imagenet_load_taxonomy_reads_wordnet_fine_to_super(tmp_path):  #add
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "imagenet_wordnet_taxonomy.json").write_text(
        json.dumps(
            {
                "taxonomy_name": "imagenet_wordnet_depth4_longest",
                "num_fine_classes": 4,
                "num_superclasses": 2,
                "fine_to_super": {"0": 1, "1": 1, "2": 0, "3": 0},
            }
        )
    )

    taxonomy = imagenet.load_taxonomy(tmp_path)

    assert set(taxonomy) == {"imagenet_wordnet_depth4_longest"}
    np.testing.assert_array_equal(
        taxonomy["imagenet_wordnet_depth4_longest"],
        np.array([1, 1, 0, 0], dtype=np.int64),
    )


def test_imagenet_dataset_spec_uses_wordnet_taxonomy(tmp_path):  #add
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "imagenet_wordnet_taxonomy.json").write_text(
        json.dumps(
            {
                "taxonomy_name": "probe_wordnet",
                "num_fine_classes": 1000,
                "num_superclasses": 2,
                "fine_to_super": {str(i): i % 2 for i in range(1000)},
            }
        )
    )

    dataset = get_dataset("imagenet")
    parents_by_level = dataset.taxonomy_parent_arrays(tmp_path)

    assert set(parents_by_level) == {"probe_wordnet"}
    assert parents_by_level["probe_wordnet"].shape == (1000,)
    assert 14 in dataset.default_k_grid


def test_imagenet_load_taxonomy_requires_canonical_labels_file(tmp_path):  #add
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    (labels_dir / "some_other_taxonomy.json").write_text("{}")

    with pytest.raises(FileNotFoundError):
        imagenet.load_taxonomy(tmp_path)
