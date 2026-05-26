import numpy as np

from .generic import load_labels_by_stem, load_rep_by_stem


CIFAR100_FINE_TO_COARSE = np.array(
    [
        4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
        3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
        6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
        0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
        5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
        16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
        10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
        2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
        16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
        18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
    ],
    dtype=np.int64,
)


def load_labels(data_root):
    """Load CIFAR-100 fine labels from pre-saved .npy files."""
    return load_labels_by_stem(data_root, "cifar100")


def load_rep(rep_name, data_root):
    """Load pre-extracted features for the given representation name."""
    return load_rep_by_stem(rep_name, data_root, "cifar100")
