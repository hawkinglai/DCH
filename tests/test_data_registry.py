from pathlib import Path

import numpy as np

from data.registry import available_datasets, get_dataset


def test_cifar100_dataset_spec_provides_taxonomy_mapping():
    assert "cifar100" in available_datasets()
    dataset = get_dataset("cifar100")

    assert dataset.num_classes == 100
    assert dataset.default_k_grid[-1] == 100

    parents_by_level = dataset.taxonomy_parent_arrays(Path("unused"))
    assert set(parents_by_level) == {"coarse"}
    assert parents_by_level["coarse"].shape == (100,)

    y_leaf = np.array([0, 1, 2, 3])
    labels_by_level = dataset.taxonomy_eval_labels_by_level(y_leaf, Path("unused"))
    np.testing.assert_array_equal(
        labels_by_level["coarse"],
        parents_by_level["coarse"][y_leaf],
    )


def test_imagenet_and_inat21_dataset_specs_are_registered():
    imagenet = get_dataset("imagenet")
    inat21 = get_dataset("inat21")

    assert imagenet.num_classes == 1000
    assert imagenet.default_k_grid[-1] == 1000
    # assert imagenet.taxonomy_parent_arrays(Path("unused")) == {}
    assert callable(imagenet.load_taxonomy)  #update

    assert inat21.num_classes == 1103
    assert inat21.default_k_grid[-1] == 1103
    assert 273 in inat21.default_k_grid
