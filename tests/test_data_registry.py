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
