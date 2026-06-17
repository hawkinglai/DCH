import torch
import numpy as np
import pandas as pd

from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from evaluations.eval import eval_partition_generic
from evaluations.metrics import dendrogram_purity

def fit_symmetric_score_hierarchy(score, k_grid, method_name, linkage_method="average"):
    score = torch.as_tensor(score, dtype=torch.float64)
    k, device = score.shape[0], score.device
    # symmetric score
    sim = 0.5 * (score + score.T)
    sim.fill_diagonal_(1.0)

    # universe the similarity matrix for various batch, cluster
    offdiag_mask = ~torch.eye(k, dtype=torch.bool, device=device)
    max_offdiag = torch.max(sim[offdiag_mask]) if k > 1 else torch.tensor(0.0, device=sim.device, dtype=sim.dtype)
    if bool(max_offdiag > 1e-12):
        sim = sim / max_offdiag
        sim.fill_diagonal_(1.0)

    dist = torch.clamp(1.0 - sim, min=0.0)
    dist.fill_diagonal_(0.0)
    dist_np = dist.detach().cpu().numpy()
    return fit_from_distance(dist_np, k_grid, method_name, linkage_method)

def fit_from_distance(dist_np, k_grid, method_name, linkage_method):
    k = int(dist_np.shape[0])
    z_link = linkage(squareform(dist_np, checks=False), method=linkage_method)
    snapshots = {}
    # Store all levels (k..2) so dendrogram_purity can find exact LCAs
    for k_cut in range(k, 1, -1):
        labels = fcluster(z_link, t=int(k_cut), criterion="maxclust") - 1
        snapshots[int(k_cut)] = [
            tuple(int(c) for c in np.flatnonzero(labels == group_id))
            for group_id in np.unique(labels)
        ]
    hierarchy = Eval_Hierarchy(snapshots=snapshots, method=method_name, k_leaf=k)
    if hierarchy.k_leaf not in hierarchy.snapshots:
        hierarchy.snapshots[hierarchy.k_leaf] = [(i,) for i in range(int(hierarchy.k_leaf))]
    return hierarchy

def evaluate_assignments_generic(method, assigns, y_leaf, k_grid, protocol_stage: str, leaf_parent: np.ndarray, selected: bool, hierarchy, extra):
    k_list = [int(k) for k in k_grid]
    tax_eval = None if leaf_parent is None else np.asarray(leaf_parent, dtype=np.int64)[np.asarray(y_leaf, dtype=np.int64)]
    rows = []
    for col, k in enumerate(k_list):
        row = eval_partition_generic(y_leaf, assigns[:, col], k, method, taxonomy_eval_labels=tax_eval)
        row["protocol_stage"] = protocol_stage
        row["selected_from_v13"] = bool(selected)
        if extra:
            row.update(extra)
        rows.append(row)
    df = pd.DataFrame(rows)
    if hierarchy is not None and leaf_parent is not None:
        n_tax = int(len(np.unique(leaf_parent)))
        df["taxonomy_DP"] = dendrogram_purity(hierarchy.snapshots, leaf_parent)
        df["multi_cut_avg_taxonomy_NMI"] = float(df[df["K"] <= n_tax]["taxonomy_NMI"].mean())
    else:
        df["taxonomy_DP"] = np.nan
        df["multi_cut_avg_taxonomy_NMI"] = np.nan
    return df


class Eval_Hierarchy:
    def __init__(self, snapshots=None, method="", k_leaf=0):
        self.snapshots = snapshots or {}
        self.method = method
        self.k_leaf = int(k_leaf)

    def assign_from_leaf(self, leaf_assign, k_grid):
        leaf_assign = np.asarray(leaf_assign, dtype=np.int64).reshape(-1)
        cols = []
        for k_raw in k_grid:
            k = int(k_raw)
            groups = self.snapshots[k]
            c2g = {}
            for group_idx, group in enumerate(groups):
                for c in group:
                    c2g[int(c)] = int(group_idx)
            cols.append(np.array([c2g[int(c)] for c in leaf_assign], dtype=np.int32))
        return np.stack(cols, axis=1)

    def evaluate_hierarchy_on_probs(self, p_eval, y_eval, k_grid, protocol_stage="eval", leaf_parent=None, extra=None):
        leaf = np.asarray(p_eval.argmax(axis=-1), dtype=np.int64)
        assign = self.assign_from_leaf(leaf, k_grid)
        return evaluate_assignments_generic(
            method=self.method,
            assigns=assign,
            y_leaf=y_eval,
            k_grid=k_grid,
            protocol_stage=protocol_stage,
            leaf_parent=leaf_parent,
            selected=False,
            hierarchy=self,
            extra=extra,
        )

        



    

    