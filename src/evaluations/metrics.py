import numpy as np
from collections import Counter

from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

def clustering_acc_hungarian(y_true: np.ndarray, y_pred: np.ndarray):
    true_ids, pred_ids = np.unique(np.asarray(y_true, dtype=np.int64)), np.unique(np.asarray(y_pred, dtype=np.int64))

    true_map = {int(v): i for i, v in enumerate(true_ids)}
    pred_map = {int(v): i for i, v in enumerate(pred_ids)}
    cm = np.zeros((len(pred_ids), len(true_ids)), dtype=np.int64)
    for pred, true in zip(y_pred, y_true):
        cm[pred_map[int(pred)], true_map[int(true)]] += 1
    row, col = linear_sum_assignment(-cm)
    return float(cm[row, col].sum() / max(len(y_true), 1))

def weighted_purity(y_true: np.ndarray, y_pred: np.ndarray):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = len(y_true)
    mass = 0
    for cluster_id in np.unique(y_pred):
        idx = y_pred == cluster_id
        counts = Counter(y_true[idx].tolist())
        if counts:
            mass += counts.most_common(1)[0][1]
    return float(mass / max(total, 1))

def dendrogram_purity(snapshots, leaf_parent):
    """Pair-weighted dendrogram purity for leaf classes with known parents."""
    leaf_parent = np.asarray(leaf_parent, dtype=np.int64).reshape(-1)
    n = len(leaf_parent)
    if n < 2:
        return float('nan')
    same_parent_pairs = 0
    purity_sum = 0.0
    available_k = sorted(snapshots.keys(), reverse=True)
    for a in range(n):
        for b in range(a + 1, n):
            if leaf_parent[a] != leaf_parent[b]:
                continue
            same_parent_pairs += 1
            lca_group = None
            for k in available_k:
                for group in snapshots[k]:
                    if a in group and b in group:
                        lca_group = group
                        break
                if lca_group is not None:
                    break
            if lca_group is None:
                continue
            parents = leaf_parent[np.asarray(lca_group, dtype=np.int64)]
            purity_sum += float(np.mean(parents == leaf_parent[a]))
    return float(purity_sum / same_parent_pairs) if same_parent_pairs else float("nan")
    