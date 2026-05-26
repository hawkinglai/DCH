import numpy as np

from data.registry import available_datasets, get_dataset


def test_cifar100_dataset_spec_provides_taxonomy_mapping():
    assert "cifar100" in available_datasets()
    dataset = get_dataset("cifar100")

    assert dataset.num_classes == 100
    assert dataset.default_k_grid[-1] == 100
    assert dataset.leaf_parent.shape == (100,)

    y_leaf = np.array([0, 1, 2, 3])
    np.testing.assert_array_equal(dataset.taxonomy_eval_labels(y_leaf), dataset.leaf_parent[y_leaf])


def test_imagenet_and_inat21_dataset_specs_are_registered():
    imagenet = get_dataset("imagenet")
    inat21 = get_dataset("inat21")

    assert imagenet.num_classes == 1000
    assert imagenet.default_k_grid[-1] == 1000
    assert imagenet.leaf_parent is None

    assert inat21.num_classes == 1103
    assert inat21.default_k_grid[-1] == 1103
    assert 273 in inat21.default_k_grid
    assert inat21.leaf_parent is None
