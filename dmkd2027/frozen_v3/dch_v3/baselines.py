"""All 10 centroid baselines (exact A2-fixed manuscript definition) + frozen-P ablations."""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from .core import row_l2, run_dch_from_P


def _sim_upgma_tree(S: np.ndarray, K: int) -> dict[int, np.ndarray]:
    sim = 0.5 * (S + S.T)
    np.fill_diagonal(sim, 1.0)
    off = ~np.eye(K, dtype=bool)
    hi = float(sim[off].max())
    if hi > 1e-12:
        sim = sim / hi
        np.fill_diagonal(sim, 1.0)
    d = np.maximum(1.0 - sim, 0.0)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    return {k: fcluster(Z, t=k, criterion="maxclust") - 1 for k in range(K, 1, -1)}


def _ward_tree(X: np.ndarray, K: int) -> dict[int, np.ndarray]:
    Z = linkage(X, method="ward")
    return {k: fcluster(Z, t=k, criterion="maxclust") - 1 for k in range(K, 1, -1)}


def _csls_tree(C: np.ndarray, K: int) -> dict[int, np.ndarray]:
    Sm = C @ C.T
    kk = min(10, K - 1)
    r = np.sort(np.where(np.eye(K, dtype=bool), -9.0, Sm), axis=1)[:, -kk:].mean(axis=1)
    return _sim_upgma_tree(2.0 * Sm - r[:, None] - r[None, :], K)


def centroid_representations(Xs: list[np.ndarray], y: np.ndarray, K: int) -> dict[str, np.ndarray]:
    """Exact manuscript centroid representations (reproducing centroid_bb.py & seen_all.py).

    - Sample-concatenated (sc):
        x_i^sc = l2([l2(x_i^(1)), ..., l2(x_i^(L))])
        mu_c = mean_{i in c} x_i^sc,  x_bar = mean_i x_i^sc
        sc_plain = l2(mu_c),  sc_mc = l2(mu_c - x_bar)
    - Equal-backbone (bb):
        per backbone l: mu_c^(l) = mean_{i in c} l2(x_i^(l)),  x_bar^(l) = mean_i l2(x_i^(l))
        bb_plain = l2([l2(mu_c^(1)), ..., l2(mu_c^(L))])
        bb_mc    = l2([l2(mu_c^(1) - x_bar^(1)), ..., l2(mu_c^(L) - x_bar^(L))])
    Streamed in chunks of 65,536 so large datasets (ImageNet 1.28M, DomainNet 410k) use minimal RAM.
    """
    y = np.asarray(y, dtype=np.int64)
    N = len(y)
    L_bb = len(Xs)
    cnt = np.bincount(y, minlength=K).astype(np.float64)
    assert np.all(cnt > 0), f"Empty classes in bank: {int((cnt == 0).sum())}"

    dims = [X.shape[1] for X in Xs]
    bb_sums = [np.zeros((K, d), dtype=np.float64) for d in dims]
    bb_tots = [np.zeros(d, dtype=np.float64) for d in dims]
    sc_sum = np.zeros((K, sum(dims)), dtype=np.float64)
    sc_tot = np.zeros(sum(dims), dtype=np.float64)

    for a in range(0, N, 65536):
        b = min(a + 65536, N)
        yy = y[a:b]
        normed = []
        for l, X in enumerate(Xs):
            xl = row_l2(np.array(X[a:b], dtype=np.float64, copy=True))
            np.add.at(bb_sums[l], yy, xl)
            bb_tots[l] += xl.sum(axis=0)
            normed.append(xl)
        xsc = row_l2(np.concatenate(normed, axis=1))
        np.add.at(sc_sum, yy, xsc)
        sc_tot += xsc.sum(axis=0)

    C_sc = sc_sum / cnt[:, None]
    mu_sc = sc_tot / float(N)
    sc_plain = row_l2(C_sc)
    sc_mc = row_l2(C_sc - mu_sc[None, :])

    C_bb = [s / cnt[:, None] for s in bb_sums]
    mu_bb = [t / float(N) for t in bb_tots]
    bb_plain = row_l2(np.concatenate([row_l2(C) for C in C_bb], axis=1))
    bb_mc = row_l2(np.concatenate([row_l2(C - m[None, :]) for C, m in zip(C_bb, mu_bb)], axis=1))

    return dict(sc_plain=sc_plain, sc_mc=sc_mc, bb_plain=bb_plain, bb_mc=bb_mc)


def all_centroid_trees(Xs: list[np.ndarray], y: np.ndarray, K: int):
    """Build all 10 centroid trees + return representations."""
    reps = centroid_representations(Xs, y, K)
    trees = {
        "sc_plain": _sim_upgma_tree(reps["sc_plain"] @ reps["sc_plain"].T, K),
        "sc_mc": _sim_upgma_tree(reps["sc_mc"] @ reps["sc_mc"].T, K),
        "sc_ward": _ward_tree(reps["sc_plain"], K),
        "sc_mc_ward": _ward_tree(reps["sc_mc"], K),
        "sc_csls": _csls_tree(reps["sc_plain"], K),
        "bb_plain": _sim_upgma_tree(reps["bb_plain"] @ reps["bb_plain"].T, K),
        "bb_mc": _sim_upgma_tree(reps["bb_mc"] @ reps["bb_mc"].T, K),
        "bb_ward": _ward_tree(reps["bb_plain"], K),
        "bb_mc_ward": _ward_tree(reps["bb_mc"], K),
        "bb_csls": _csls_tree(reps["bb_plain"], K),
    }
    return trees, reps


def ablation_trees(P: np.ndarray, K: int, centroids_bb_plain: np.ndarray | None = None):
    """Frozen-P ablation & control trees (same P as DCH v3)."""
    specs = {
        "Raw": ("Raw", "unscaled", "average"),
        "Raw_rowL2": ("Raw", "row-L2", "average"),
        "Global_Prior": ("Global-Prior", "row-L2", "average"),
        "Masked_Prior": ("Masked-Prior", "row-L2", "average"),
        "QI_macro": ("QI-macro", "row-L2", "average"),
        "Unscaled": ("QI-micro", "unscaled", "average"),
        "Log_Lift": ("Log-Lift", "row-L2", "average"),
        "Control_WardRh": ("QI-micro", "row-L2", "ward_rh"),
    }
    out = {}
    infos = {}
    for name, (null, sc, lk) in specs.items():
        L, info = run_dch_from_P(
            P, K, null=null, scaling=sc, linkage_method=lk,
            centroids_bb_plain=centroids_bb_plain,
        )
        out[name] = L
        infos[name] = info
    return out, infos
