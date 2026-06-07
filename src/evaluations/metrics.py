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

def leaf_purity(y_true: np.ndarray, y_pred: np.ndarray):
    """TreeVAE leaf purity: sample-weighted majority-label purity per leaf."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    total = len(y_true)
    mass = 0
    for cluster_id in np.unique(y_pred):
        idx = y_pred == cluster_id
        counts = Counter(y_true[idx].tolist())
        if counts:
            mass += counts.most_common(1)[0][1]
    return float(mass / max(total, 1))


def weighted_purity(y_true: np.ndarray, y_pred: np.ndarray):
    """Backward-compatible name for sample-weighted leaf purity."""
    return leaf_purity(y_true, y_pred)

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


def official_dendrogram_purity(snapshots, y_true: np.ndarray, leaf_assign: np.ndarray, cut_k: int):  #add
    """Sample-level dendrogram purity for a hierarchy cut.

    This follows the TreeVAE-style definition: for every same-label sample
    pair, find the pair's least common ancestor in the induced tree and add the
    fraction of samples in that ancestor sharing the pair label.
    """
    if int(cut_k) not in snapshots:
        raise ValueError(f"snapshots do not contain requested cut_k={int(cut_k)}")
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    leaf_assign = np.asarray(leaf_assign, dtype=np.int64).reshape(-1)
    if len(y_true) != len(leaf_assign):
        raise ValueError("y_true and leaf_assign must have the same length")
    if len(y_true) == 0:
        return float("nan")

    labels, y_compact = np.unique(y_true, return_inverse=True)
    label_count = np.bincount(y_compact, minlength=len(labels)).astype(np.int64)
    total_pairs = int(np.sum(label_count * (label_count - 1) // 2))
    if total_pairs <= 0:
        return float("nan")

    cut_groups = [tuple(int(c) for c in group) for group in snapshots[int(cut_k)]]
    num_cut_leaves = len(cut_groups)
    if num_cut_leaves == 0:
        return float("nan")

    original_to_cut = {}
    for cut_id, group in enumerate(cut_groups):
        for leaf in group:
            original_to_cut[int(leaf)] = int(cut_id)

    nodes = {frozenset([i]) for i in range(num_cut_leaves)}
    for k, groups in snapshots.items():
        if int(k) > int(cut_k):
            continue
        for group in groups:
            mapped = {original_to_cut[int(leaf)] for leaf in group if int(leaf) in original_to_cut}
            if mapped:
                nodes.add(frozenset(mapped))
    root = frozenset(range(num_cut_leaves))
    nodes.add(root)

    children = {node: [] for node in nodes}
    for node in nodes:
        if node == root:
            continue
        candidates = [candidate for candidate in nodes if node < candidate]
        parent = min(candidates, key=len) if candidates else root
        children[parent].append(node)

    singleton_counts = {}
    for cut_id in range(num_cut_leaves):
        idx = leaf_assign == cut_id
        singleton_counts[frozenset([cut_id])] = np.bincount(
            y_compact[idx],
            minlength=len(labels),
        ).astype(np.int64)

    counts_cache = {}

    def node_counts(node):
        if node in counts_cache:
            return counts_cache[node]
        if len(node) == 1:
            out = singleton_counts.get(node, np.zeros(len(labels), dtype=np.int64))
        else:
            out = np.zeros(len(labels), dtype=np.int64)
            for child in children[node]:
                out = out + node_counts(child)
        counts_cache[node] = out
        return out

    def pair_counts(counts):
        return counts * (counts - 1) // 2

    purity = 0.0
    for node in nodes:
        counts = node_counts(node)
        node_total = int(counts.sum())
        if node_total <= 0:
            continue
        lca_pairs = pair_counts(counts).astype(np.int64)
        for child in children[node]:
            lca_pairs = lca_pairs - pair_counts(node_counts(child)).astype(np.int64)
        positive = lca_pairs > 0
        if np.any(positive):
            purity += float(np.sum(lca_pairs[positive] * (counts[positive] / node_total)))
    return float(purity / total_pairs)
