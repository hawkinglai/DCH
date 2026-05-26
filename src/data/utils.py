import numpy as np


def sample_per_class(y, n, seed):
    """Sample n examples per class from label array y.

    If n <= 0, returns all indices (full dataset).
    """
    if n <= 0:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    pieces = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        size = min(int(n), len(idx))
        pieces.append(rng.choice(idx, size=size, replace=False))
    out = np.concatenate(pieces).astype(np.int64)
    rng.shuffle(out)
    return out
