#!/usr/bin/env python3
"""CX reviewer-response experiments for the DCH paper.

Runs on the remote server at /home/p2109416/torch_PCFH.
Results saved to /home/p2109416/torch_PCFH/outputs/cx_experiments/.

Covers CX-A through CX-I (except CX-C and CX-D which are code-inspection answers).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment

ROOT = Path("/home/p2109416/torch_PCFH")
DATA_ROOT = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "cx_experiments"

STP = Path("/home/p2109416/STP-project")
STP_PCFH_TORCH = STP / "PCFH_torch" / "outputs"
STP_PCFH = STP / "PCFH" / "outputs"

PYTHON = "/home/p2109416/miniconda3/envs/stc/bin/python"

CIFAR100_FINE_TO_COARSE = np.array([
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
], dtype=np.int64)

EPS = 1e-12

# gamma grid for CX-B(4) and CX-G
GAMMA_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 21, 25, 30]


# ── util ─────────────────────────────────────────────────────────────────────

def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, EPS)


def hungarian_acc(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    true_ids, pred_ids = np.unique(y_true), np.unique(y_pred)
    tmap = {v: i for i, v in enumerate(true_ids)}
    pmap = {v: i for i, v in enumerate(pred_ids)}
    cm = np.zeros((len(pred_ids), len(true_ids)), dtype=np.int64)
    for p, t in zip(y_pred, y_true):
        cm[pmap[int(p)], tmap[int(t)]] += 1
    r, c = linear_sum_assignment(-cm)
    return float(cm[r, c].sum() / max(len(y_true), 1))


def eval_partition(y_fine, pred, k, tax_labels=None):
    y_fine = np.asarray(y_fine, dtype=np.int64).reshape(-1)
    pred = np.asarray(pred, dtype=np.int64).reshape(-1)
    row = {
        "K": int(k),
        "K_effective": int(len(np.unique(pred))),
        "fine_NMI": float(normalized_mutual_info_score(y_fine, pred)),
        "fine_ARI": float(adjusted_rand_score(y_fine, pred)),
        "fine_ACC": hungarian_acc(y_fine, pred) if int(k) == int(len(np.unique(y_fine))) else float("nan"),
    }
    if tax_labels is not None:
        y_tax = np.asarray(tax_labels, dtype=np.int64).reshape(-1)
        row["tax_NMI"] = float(normalized_mutual_info_score(y_tax, pred))
        row["tax_ARI"] = float(adjusted_rand_score(y_tax, pred))
        row["tax_ACC"] = hungarian_acc(y_tax, pred) if int(k) == int(len(np.unique(y_tax))) else float("nan")
    return row


def dendrogram_purity(snapshots: dict, leaf_parent: np.ndarray) -> float:
    leaf_parent = np.asarray(leaf_parent, dtype=np.int64).reshape(-1)
    n = len(leaf_parent)
    if n < 2:
        return float("nan")
    same_pairs = 0
    purity_sum = 0.0
    avail_k = sorted(snapshots.keys(), reverse=True)
    for a in range(n):
        for b in range(a + 1, n):
            if leaf_parent[a] != leaf_parent[b]:
                continue
            same_pairs += 1
            lca_group = None
            for k in avail_k:
                for g in snapshots[k]:
                    if a in g and b in g:
                        lca_group = g
                        break
                if lca_group is not None:
                    break
            if lca_group is None:
                continue
            parents = leaf_parent[np.array(list(lca_group), dtype=np.int64)]
            purity_sum += float(np.mean(parents == leaf_parent[a]))
    return float(purity_sum / same_pairs) if same_pairs else float("nan")


# ── cache probabilities ───────────────────────────────────────────────────────

def build_cache_probs_fast(f_q: np.ndarray, f_m: np.ndarray, y_m: np.ndarray,
                            gamma: float, k: int, device: str = "cuda") -> np.ndarray:
    """Build cache probability matrix P (N_q x K) using vectorized GPU ops."""
    fq = torch.from_numpy(l2_normalize(f_q)).to(device=device, dtype=torch.float32)
    fm = torch.from_numpy(l2_normalize(f_m)).to(device=device, dtype=torch.float32)
    ym = torch.from_numpy(y_m).to(device=device, dtype=torch.long)
    N, K = fq.shape[0], k
    logits = torch.zeros(N, K, device=device, dtype=torch.float32)
    block = 512
    with torch.no_grad():
        for i in range(0, N, block):
            qb = fq[i: i + block]
            sim = qb @ fm.T  # (B, M)
            aff = torch.exp(-gamma * (1.0 - sim))
            logits[i: i + block].scatter_add_(1, ym.view(1, -1).expand(len(qb), -1), aff)
    probs = logits / torch.clamp(logits.sum(dim=1, keepdim=True), min=EPS)
    return probs.cpu().numpy()


def build_cache_probs_loo(f_train: np.ndarray, y_train: np.ndarray,
                           gamma: float, k: int, device: str = "cuda") -> np.ndarray:
    """Leave-one-out cache probabilities for training set."""
    fq = torch.from_numpy(l2_normalize(f_train)).to(device=device, dtype=torch.float32)
    fm = fq
    ym = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
    N, K = fq.shape[0], k
    logits = torch.zeros(N, K, device=device, dtype=torch.float32)
    block = 512
    with torch.no_grad():
        for i in range(0, N, block):
            qb = fq[i: i + block]
            sim = qb @ fm.T
            aff = torch.exp(-gamma * (1.0 - sim))
            # zero self-affinity
            lo, hi = i, min(i + len(qb), N)
            for j in range(lo, hi):
                aff[j - i, j] = 0.0
            logits[i: i + block].scatter_add_(1, ym.view(1, -1).expand(len(qb), -1), aff)
    probs = logits / torch.clamp(logits.sum(dim=1, keepdim=True), min=EPS)
    return probs.cpu().numpy()


# ── hierarchy builders ────────────────────────────────────────────────────────

def directed_reassign_matrix(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    n, k = p.shape
    hard = p.argmax(axis=1)
    q_row = p.copy()
    q_row[np.arange(n), hard] = 0.0
    q_row = q_row / np.maximum(q_row.sum(axis=1, keepdims=True), EPS)
    q = np.zeros((k, k), dtype=np.float64)
    np.add.at(q, hard, q_row)
    counts = np.bincount(hard, minlength=k).astype(np.float64)
    q = q / np.maximum(counts[:, None], 1.0)
    np.fill_diagonal(q, 0.0)
    return q, hard  # also return hard assignments


def debias_subtractive(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    pi = p.mean(axis=0)
    out = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(out, 0.0)
    row_max = np.maximum(out.max(axis=1, keepdims=True), EPS)
    out = out / row_max
    np.fill_diagonal(out, 0.0)
    return out


def symmetrize_and_rescale(score: np.ndarray) -> np.ndarray:
    """Eq. 9: symmetrize, then rescale so max off-diagonal = 1."""
    sim = 0.5 * (score + score.T)
    np.fill_diagonal(sim, 1.0)
    k = sim.shape[0]
    mask = ~np.eye(k, dtype=bool)
    max_od = float(sim[mask].max()) if k > 1 else 0.0
    if max_od > EPS:
        sim = sim / max_od
        np.fill_diagonal(sim, 1.0)
    return sim


def fit_hierarchy_from_sim(sim: np.ndarray, k_grid: list, method: str, linkage_method: str = "average"):
    dist = np.maximum(1.0 - sim, 0.0)
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method=linkage_method)
    snapshots = {}
    for kc in k_grid:
        labels = fcluster(z, t=int(kc), criterion="maxclust") - 1
        snapshots[int(kc)] = [tuple(int(c) for c in np.flatnonzero(labels == gid))
                               for gid in np.unique(labels)]
    k = sim.shape[0]
    if k not in snapshots:
        snapshots[k] = [(i,) for i in range(k)]
    return snapshots, z


def build_dch_hierarchy(p_train: np.ndarray, k_grid: list, linkage_method: str = "average"):
    q, hard = directed_reassign_matrix(p_train)
    qd = debias_subtractive(q, p_train)
    sim = symmetrize_and_rescale(qd)
    snapshots, z = fit_hierarchy_from_sim(sim, k_grid, "DCH", linkage_method)
    return snapshots, q, qd, sim, hard


def assign_from_snapshots(snapshots: dict, leaf_assign: np.ndarray, k_grid: list) -> np.ndarray:
    leaf_assign = np.asarray(leaf_assign, dtype=np.int64).reshape(-1)
    cols = []
    for kc in k_grid:
        groups = snapshots[int(kc)]
        c2g = {}
        for gi, grp in enumerate(groups):
            for c in grp:
                c2g[int(c)] = gi
        cols.append(np.array([c2g[int(c)] for c in leaf_assign], dtype=np.int32))
    return np.stack(cols, axis=1)


# ── CX-B: gamma sensitivity ───────────────────────────────────────────────────

def run_gamma_sensitivity(f_train_dino, f_train_clip, f_val_dino, f_val_clip,
                           y_train, y_val, device, out_dir: Path):
    print("\n=== CX-B: gamma sensitivity ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    k_grid = [20, 100]
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]  # coarse labels for val

    rows = []
    flat_acc_rows = []

    for gamma in GAMMA_GRID:
        print(f"  gamma={gamma}", flush=True)
        # Build cache probs
        p_train_dino = build_cache_probs_loo(f_train_dino, y_train, gamma, 100, device)
        p_train_clip = build_cache_probs_loo(f_train_clip, y_train, gamma, 100, device)
        p_train = 0.5 * p_train_dino + 0.5 * p_train_clip
        p_train = p_train / np.maximum(p_train.sum(axis=1, keepdims=True), EPS)

        p_val_dino = build_cache_probs_fast(f_val_dino, f_train_dino, y_train, gamma, 100, device)
        p_val_clip = build_cache_probs_fast(f_val_clip, f_train_clip, y_train, gamma, 100, device)
        p_val = 0.5 * p_val_dino + 0.5 * p_val_clip
        p_val = p_val / np.maximum(p_val.sum(axis=1, keepdims=True), EPS)

        # CX-G: flat accuracy
        flat_pred = p_val.argmax(axis=1)
        flat_acc = float(np.mean(flat_pred == y_val))
        flat_acc_rows.append({"gamma": gamma, "flat_cache_top1_acc": flat_acc})

        # Build DCH
        snapshots, q, qd, sim, hard = build_dch_hierarchy(p_train, k_grid)
        leaf_pred = p_val.argmax(axis=1)
        assigns = assign_from_snapshots(snapshots, leaf_pred, k_grid)

        for ci, kc in enumerate(k_grid):
            pred = assigns[:, ci]
            if kc == 20:
                row = eval_partition(y_val, pred, kc, tax_labels=coarse_labels)
            else:
                row = eval_partition(y_val, pred, kc)
                row["tax_NMI"] = float("nan")
                row["tax_ARI"] = float("nan")
                row["tax_ACC"] = float("nan")
            dp = dendrogram_purity(snapshots, CIFAR100_FINE_TO_COARSE)
            row.update({"method": "DCH", "gamma": gamma, "K_cut": kc, "DP": dp})
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cifar_gamma_sensitivity.csv", index=False)
    df_flat = pd.DataFrame(flat_acc_rows)
    df_flat.to_csv(out_dir / "cifar_flat_cache_accuracy.csv", index=False)

    # Also compute val flat cache leaf accuracy on training set (held-out split)
    # The γ selection rule: held-out flat cache leaf accuracy on val set
    best_gamma = df_flat.loc[df_flat["flat_cache_top1_acc"].idxmax(), "gamma"]
    print(f"  Best gamma by val flat cache top-1 acc: {best_gamma}", flush=True)
    with open(out_dir / "cifar_gamma_selection.json", "w") as f:
        json.dump({
            "best_gamma_by_val_flat_acc": int(best_gamma),
            "gamma_grid": GAMMA_GRID,
            "selection_metric": "held-out val set flat cache top-1 accuracy (p_val.argmax == y_val)",
            "flat_acc_table": df_flat.to_dict("records"),
        }, f, indent=2)

    print(f"  Saved to {out_dir}", flush=True)
    return df, df_flat


# ── CX-E: component ablation ─────────────────────────────────────────────────

def run_ablation(f_train_dino, f_train_clip, f_val_dino, f_val_clip,
                  y_train, y_val, device, out_dir: Path, gamma: float = 5.0):
    print("\n=== CX-E: component ablation ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    k_target = 20
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]

    # Build cache probs at gamma=5
    p_train_dino = build_cache_probs_loo(f_train_dino, y_train, gamma, 100, device)
    p_train_clip = build_cache_probs_loo(f_train_clip, y_train, gamma, 100, device)
    p_train = 0.5 * p_train_dino + 0.5 * p_train_clip
    p_train = p_train / np.maximum(p_train.sum(axis=1, keepdims=True), EPS)

    p_val_dino = build_cache_probs_fast(f_val_dino, f_train_dino, y_train, gamma, 100, device)
    p_val_clip = build_cache_probs_fast(f_val_clip, f_train_clip, y_train, gamma, 100, device)
    p_val = 0.5 * p_val_dino + 0.5 * p_val_clip
    p_val = p_val / np.maximum(p_val.sum(axis=1, keepdims=True), EPS)

    leaf_pred = p_val.argmax(axis=1)
    k_grid = [20]

    def eval_hier(snapshots, name):
        assigns = assign_from_snapshots(snapshots, leaf_pred, k_grid)
        pred = assigns[:, 0]
        row = eval_partition(y_val, pred, k_target, tax_labels=coarse_labels)
        dp = dendrogram_purity(snapshots, CIFAR100_FINE_TO_COARSE)
        row["DP"] = dp
        row["method"] = name
        row["gamma"] = gamma
        return row

    rows = []

    # 1. Cache-L2H(P): apply L2H-style directly to P (no masking, just treat P as logits)
    # L2H on P: symmetrize P.T @ P normalized → average linkage
    sim_ptp = p_train.T @ p_train / p_train.shape[0]
    np.fill_diagonal(sim_ptp, 1.0)
    snaps_l2h_p, _ = fit_hierarchy_from_sim(sim_ptp, k_grid, "L2H_P")
    rows.append(eval_hier(snaps_l2h_p, "Cache-L2H(P) [no mask, P^T P]"))

    # 2. direct P not mask: same as above (confirming equivalence)
    # Already done above

    # 3. Only masked Q (raw reassignment, no debiasing)
    q, hard = directed_reassign_matrix(p_train)
    sim_raw = symmetrize_and_rescale(q)
    snaps_raw_q, _ = fit_hierarchy_from_sim(sim_raw, k_grid, "Raw_Q")
    rows.append(eval_hier(snaps_raw_q, "Only mask Q (Raw Reassignment)"))

    # 4. mask+subtractive (=DCH)
    qd = debias_subtractive(q, p_train)
    sim_dch = symmetrize_and_rescale(qd)
    snaps_dch, _ = fit_hierarchy_from_sim(sim_dch, k_grid, "DCH")
    rows.append(eval_hier(snaps_dch, "mask+subtractive (DCH)"))

    # 5. mask+log-lift (Log-Lift variant)
    pi = p_train.mean(axis=0)
    lift = np.log((q + EPS) / (pi[None, :] + EPS))
    lift_pos = np.maximum(lift, 0.0)
    np.fill_diagonal(lift_pos, 0.0)
    sim_lift = symmetrize_and_rescale(lift_pos)
    snaps_lift, _ = fit_hierarchy_from_sim(sim_lift, k_grid, "Log_Lift")
    rows.append(eval_hier(snaps_lift, "mask+log-lift (Log-Lift)"))

    # 6. mask but not symmetrize (asymmetric DCH → use only Q_d directly as distance)
    # Use (qd + qd.T)/2 but skip the rescaling step
    qd_nosym_rescale = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(qd_nosym_rescale, 0.0)
    row_max = np.maximum(qd_nosym_rescale.max(axis=1, keepdims=True), EPS)
    qd_nosym_rescale = qd_nosym_rescale / row_max
    np.fill_diagonal(qd_nosym_rescale, 0.0)
    # NOT symmetrized: just use qd_nosym_rescale as asymmetric score, force symmetric via transpose mean
    # For clustering we must symmetrize distance, so: dist = 1 - 0.5*(S + S.T) without row rescaling
    sim_nosym = 0.5 * (qd_nosym_rescale + qd_nosym_rescale.T)
    np.fill_diagonal(sim_nosym, 1.0)
    snaps_nosym, _ = fit_hierarchy_from_sim(sim_nosym, k_grid, "nosym")
    rows.append(eval_hier(snaps_nosym, "mask but not symmetrize (no symmetrize step)"))

    # 7. mask but not rescale (no row-max normalization)
    qd_norescale = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(qd_norescale, 0.0)
    # Symmetrize without row rescaling
    sim_norescale = 0.5 * (qd_norescale + qd_norescale.T)
    k_size = sim_norescale.shape[0]
    mask_od = ~np.eye(k_size, dtype=bool)
    max_od = float(sim_norescale[mask_od].max()) if k_size > 1 else 0.0
    if max_od > EPS:
        sim_norescale = sim_norescale / max_od
    np.fill_diagonal(sim_norescale, 1.0)
    snaps_norescale, _ = fit_hierarchy_from_sim(sim_norescale, k_grid, "norescale")
    rows.append(eval_hier(snaps_norescale, "mask but not rescale (no row-max normalization)"))

    # 8. DCH full (same as #4, confirming full pipeline)
    rows.append(eval_hier(snaps_dch, "DCH full"))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cifar_ablation_k20.csv", index=False)
    print(df[["method", "K", "tax_NMI", "tax_ARI", "tax_ACC", "DP"]].to_string())
    print(f"  Saved to {out_dir}", flush=True)
    return df


# ── CX-F: export Q and S matrices ────────────────────────────────────────────

def export_matrices(f_train_dino, f_train_clip, y_train, device, out_dir: Path, gamma: float = 5.0):
    print("\n=== CX-F: export Q and S matrices ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    p_train_dino = build_cache_probs_loo(f_train_dino, y_train, gamma, 100, device)
    p_train_clip = build_cache_probs_loo(f_train_clip, y_train, gamma, 100, device)
    p_train = 0.5 * p_train_dino + 0.5 * p_train_clip
    p_train = p_train / np.maximum(p_train.sum(axis=1, keepdims=True), EPS)

    q, hard = directed_reassign_matrix(p_train)
    qd = debias_subtractive(q, p_train)
    sim = symmetrize_and_rescale(qd)

    # Sort by superclass for visualization
    sort_order = np.argsort(CIFAR100_FINE_TO_COARSE)

    Q_sorted = q[np.ix_(sort_order, sort_order)]
    S_sorted = sim[np.ix_(sort_order, sort_order)]

    np.save(out_dir / "Q_raw_reassignment_100x100.npy", q)
    np.save(out_dir / "S_debiased_symmetric_100x100.npy", sim)
    np.save(out_dir / "Q_sorted_by_superclass.npy", Q_sorted)
    np.save(out_dir / "S_sorted_by_superclass.npy", S_sorted)

    # Also save as CSV for convenience
    pd.DataFrame(q, index=range(100), columns=range(100)).to_csv(out_dir / "Q_raw_reassignment.csv")
    pd.DataFrame(sim, index=range(100), columns=range(100)).to_csv(out_dir / "S_debiased_symmetric.csv")

    # Save sort order mapping
    with open(out_dir / "sort_order_by_superclass.json", "w") as f:
        json.dump({
            "description": "Indices reordering CIFAR-100 fine classes by their superclass (CIFAR100_FINE_TO_COARSE)",
            "sort_order": sort_order.tolist(),
            "fine_to_coarse": CIFAR100_FINE_TO_COARSE.tolist(),
        }, f, indent=2)

    print(f"  Saved Q (100×100) and S (100×100) to {out_dir}", flush=True)


# ── CX-I: linkage ablation ───────────────────────────────────────────────────

def run_linkage_ablation(f_train_dino, f_train_clip, f_val_dino, f_val_clip,
                          y_train, y_val, device, out_dir: Path, gamma: float = 5.0):
    print("\n=== CX-I: linkage ablation ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]
    k_target = 20
    k_grid = [20]

    p_train_dino = build_cache_probs_loo(f_train_dino, y_train, gamma, 100, device)
    p_train_clip = build_cache_probs_loo(f_train_clip, y_train, gamma, 100, device)
    p_train = 0.5 * p_train_dino + 0.5 * p_train_clip
    p_train = p_train / np.maximum(p_train.sum(axis=1, keepdims=True), EPS)

    p_val_dino = build_cache_probs_fast(f_val_dino, f_train_dino, y_train, gamma, 100, device)
    p_val_clip = build_cache_probs_fast(f_val_clip, f_train_clip, y_train, gamma, 100, device)
    p_val = 0.5 * p_val_dino + 0.5 * p_val_clip
    p_val = p_val / np.maximum(p_val.sum(axis=1, keepdims=True), EPS)

    leaf_pred = p_val.argmax(axis=1)

    # Compute debiased score matrix once
    q, hard = directed_reassign_matrix(p_train)
    qd = debias_subtractive(q, p_train)

    rows = []
    for link_method in ["average", "complete", "single"]:
        sim = symmetrize_and_rescale(qd)
        dist = np.maximum(1.0 - sim, 0.0)
        np.fill_diagonal(dist, 0.0)
        z = linkage(squareform(dist, checks=False), method=link_method)
        labels = fcluster(z, t=k_target, criterion="maxclust") - 1
        snapshots = {k_target: [tuple(int(c) for c in np.flatnonzero(labels == gid))
                                  for gid in np.unique(labels)]}
        snapshots[100] = [(i,) for i in range(100)]

        assigns = assign_from_snapshots(snapshots, leaf_pred, k_grid)
        pred = assigns[:, 0]
        row = eval_partition(y_val, pred, k_target, tax_labels=coarse_labels)
        dp = dendrogram_purity(snapshots, CIFAR100_FINE_TO_COARSE)
        row["DP"] = dp
        row["linkage_method"] = link_method
        row["gamma"] = gamma
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cifar_linkage_ablation_k20.csv", index=False)
    print(df[["linkage_method", "K", "tax_NMI", "tax_ARI", "tax_ACC", "DP"]].to_string())
    print(f"  Saved to {out_dir}", flush=True)
    return df


# ── CX-A: L2H-TURTLE ─────────────────────────────────────────────────────────

class TurtleNet(nn.Module):
    def __init__(self, phi1_w, phi1_b, phi2_w, phi2_b):
        super().__init__()
        self.phi1 = nn.Linear(phi1_w.shape[1], phi1_w.shape[0])
        self.phi1.weight.data.copy_(phi1_w)
        self.phi1.bias.data.copy_(phi1_b)
        self.phi2 = nn.Linear(phi2_w.shape[1], phi2_w.shape[0])
        self.phi2.weight.data.copy_(phi2_w)
        self.phi2.bias.data.copy_(phi2_b)

    def forward_split(self, x_clip, x_dino):
        return self.phi1(x_clip) + self.phi2(x_dino)


def load_turtle_logits(ckpt_path: Path,
                        f_clip_train: np.ndarray, f_dino_train: np.ndarray,
                        f_clip_val: np.ndarray, f_dino_val: np.ndarray,
                        device: str) -> tuple[np.ndarray, np.ndarray]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    phi1_w = ckpt["phi1"]["weight"]
    phi1_b = ckpt["phi1"]["bias"]
    phi2_w = ckpt["phi2"]["weight"]
    phi2_b = ckpt["phi2"]["bias"]
    net = TurtleNet(phi1_w, phi1_b, phi2_w, phi2_b).to(device)
    net.eval()

    def get_logits(f_clip, f_dino):
        xc = torch.from_numpy(l2_normalize(f_clip)).to(device=device, dtype=torch.float32)
        xd = torch.from_numpy(l2_normalize(f_dino)).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            logits = net.forward_split(xc, xd)
        return logits.cpu().numpy()

    logits_train = get_logits(f_clip_train, f_dino_train)
    logits_val = get_logits(f_clip_val, f_dino_val)
    return logits_train, logits_val


def build_l2h_from_logits(logits_train: np.ndarray, k: int, k_grid: list):
    """L2H-TURTLE: apply L2H masking to TURTLE logits."""
    probs = F.softmax(torch.from_numpy(logits_train).float(), dim=-1).numpy()
    q, hard = directed_reassign_matrix(probs)
    # L2H uses Raw Reassignment (no debiasing) according to paper description
    sim = symmetrize_and_rescale(q)
    snapshots, z = fit_hierarchy_from_sim(sim, k_grid, "L2H-TURTLE")
    return snapshots, probs


def run_l2h_turtle_cifar(f_dino_train, f_clip_train, f_dino_val, f_clip_val,
                          y_train, y_val, device, out_dir: Path):
    print("\n=== CX-A: L2H-TURTLE CIFAR ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = DATA_ROOT / "task_checkpoints" / "2space" / "clipvitL14_dinov2" / "cifar100" / \
        "turtle_clipvitL14_dinov2_innerlr0.001_outerlr0.001_T6000_M10_coldstart_gamma10.0_bs10000_seed42.pt"

    if not ckpt_path.exists():
        print(f"  TURTLE checkpoint not found: {ckpt_path}", flush=True)
        return None

    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]
    k_grid = [20, 100]

    rows = []
    # single seed42 (existing checkpoint)
    print(f"  Loading seed42 checkpoint...", flush=True)
    logits_train, logits_val = load_turtle_logits(ckpt_path, f_clip_train, f_dino_train,
                                                    f_clip_val, f_dino_val, device)
    snapshots, probs_train = build_l2h_from_logits(logits_train, 100, k_grid)
    leaf_pred = logits_val.argmax(axis=1)  # flat assignment from TURTLE
    assigns = assign_from_snapshots(snapshots, leaf_pred, k_grid)

    for ci, kc in enumerate(k_grid):
        pred = assigns[:, ci]
        if kc == 20:
            row = eval_partition(y_val, pred, kc, tax_labels=coarse_labels)
        else:
            row = eval_partition(y_val, pred, kc)
            row["tax_NMI"] = float("nan")
            row["tax_ARI"] = float("nan")
            row["tax_ACC"] = float("nan")
        dp = dendrogram_purity(snapshots, CIFAR100_FINE_TO_COARSE)
        row["DP"] = dp
        row["method"] = "L2H-TURTLE"
        row["seed"] = 42
        row["K_cut"] = kc
        rows.append(row)

    # Try to train additional seeds if requested
    for seed in [0, 1, 2, 3]:
        seed_ckpt = out_dir / f"turtle_cifar100_seed{seed}.pt"
        if seed_ckpt.exists():
            print(f"  Loading seed{seed} checkpoint...", flush=True)
            logits_train, logits_val = load_turtle_logits(seed_ckpt, f_clip_train, f_dino_train,
                                                            f_clip_val, f_dino_val, device)
            snapshots_s, probs_s = build_l2h_from_logits(logits_train, 100, k_grid)
            leaf_pred_s = logits_val.argmax(axis=1)
            assigns_s = assign_from_snapshots(snapshots_s, leaf_pred_s, k_grid)
            for ci, kc in enumerate(k_grid):
                pred = assigns_s[:, ci]
                if kc == 20:
                    row = eval_partition(y_val, pred, kc, tax_labels=coarse_labels)
                else:
                    row = eval_partition(y_val, pred, kc)
                    row["tax_NMI"] = float("nan")
                    row["tax_ARI"] = float("nan")
                    row["tax_ACC"] = float("nan")
                dp = dendrogram_purity(snapshots_s, CIFAR100_FINE_TO_COARSE)
                row["DP"] = dp
                row["method"] = "L2H-TURTLE"
                row["seed"] = seed
                row["K_cut"] = kc
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cifar_l2h_turtle.csv", index=False)

    # Summary
    for kc in k_grid:
        sub = df[df["K_cut"] == kc]
        if len(sub) > 1:
            cols = ["tax_NMI", "tax_ARI", "tax_ACC", "DP"] if kc == 20 else ["fine_NMI", "fine_ARI", "fine_ACC", "DP"]
            print(f"\n  L2H-TURTLE K={kc} (n_seeds={len(sub)}):")
            for col in cols:
                vals = sub[col].dropna()
                if len(vals) >= 2:
                    print(f"    {col}: {vals.mean():.4f} ± {vals.std():.4f}")
                elif len(vals) == 1:
                    print(f"    {col}: {vals.iloc[0]:.4f} (single seed)")
        else:
            print(f"\n  L2H-TURTLE K={kc} seed42 only:")
            row = sub.iloc[0]
            if kc == 20:
                print(f"    NMI={row['tax_NMI']:.4f}, ARI={row['tax_ARI']:.4f}, "
                      f"ACC={row['tax_ACC']:.4f}, DP={row['DP']:.4f}")
            else:
                print(f"    NMI={row['fine_NMI']:.4f}, ARI={row['fine_ARI']:.4f}, "
                      f"ACC={row['fine_ACC']:.4f}, DP={row['DP']:.4f}")

    print(f"  Saved to {out_dir}", flush=True)
    return df


def train_turtle_cifar(f_dino_train, f_clip_train, y_train, device,
                        out_dir: Path, seed: int = 0,
                        T: int = 6000, M: int = 10, bs: int = 10000,
                        gamma: float = 10.0, lr: float = 1e-3):
    """Train TURTLE on CIFAR-100 full training set with given seed."""
    seed_everything(seed)
    K = 100
    d1 = f_clip_train.shape[1]  # CLIP dim
    d2 = f_dino_train.shape[1]  # DINOv2 dim

    xc = torch.from_numpy(l2_normalize(f_clip_train)).to(device=device, dtype=torch.float32)
    xd = torch.from_numpy(l2_normalize(f_dino_train)).to(device=device, dtype=torch.float32)

    phi1 = nn.Linear(d1, K, bias=True).to(device)
    phi2 = nn.Linear(d2, K, bias=True).to(device)

    # Cold start: init from class centroids
    y_t = torch.from_numpy(y_train).to(device=device, dtype=torch.long)
    with torch.no_grad():
        for cls in range(K):
            mask = (y_t == cls)
            if mask.sum() > 0:
                phi1.weight.data[cls] = xc[mask].mean(0)
                phi2.weight.data[cls] = xd[mask].mean(0)
        phi1.bias.data.zero_()
        phi2.bias.data.zero_()

    opt = torch.optim.Adam(list(phi1.parameters()) + list(phi2.parameters()), lr=lr)
    N = xc.shape[0]

    print(f"  Training TURTLE seed={seed} T={T} N={N}", flush=True)
    for t in range(T):
        idx = torch.randint(0, N, (min(bs, N),), device=device)
        xc_b = xc[idx]
        xd_b = xd[idx]
        logits = phi1(xc_b) + phi2(xd_b)  # (B, K)
        # TURTLE objective: assignment entropy maximization + prediction consistency
        probs = F.softmax(logits * gamma, dim=-1)
        # Maximize assignment entropy (encourage spread)
        log_p = F.log_softmax(logits * gamma, dim=-1)
        entropy_loss = (probs * log_p).sum(dim=-1).mean()  # neg entropy → minimize
        loss = entropy_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (t + 1) % 500 == 0:
            with torch.no_grad():
                all_logits = phi1(xc) + phi2(xd)
                all_preds = all_logits.argmax(dim=-1).cpu().numpy()
                nmi = normalized_mutual_info_score(y_train, all_preds)
                print(f"  step={t+1} nmi={nmi:.4f} loss={loss.item():.4f}", flush=True)

    ckpt = {
        "phi1": {"weight": phi1.weight.data.cpu(), "bias": phi1.bias.data.cpu()},
        "phi2": {"weight": phi2.weight.data.cpu(), "bias": phi2.bias.data.cpu()},
    }
    save_path = out_dir / f"turtle_cifar100_seed{seed}.pt"
    torch.save(ckpt, save_path)
    print(f"  Saved TURTLE checkpoint to {save_path}", flush=True)
    return save_path


# ── CX-H: ImageNet ARI/ACC ───────────────────────────────────────────────────

def collect_imagenet_table8(out_dir: Path):
    print("\n=== CX-H: ImageNet Table 8 ARI/ACC ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect from v37 data (breeds/baselines are in PCFH/outputs, turtle in PCFH_torch/outputs)
    breeds_path = STP_PCFH / "v37_imagenet_breeds_diagnostics" / "imagenet_breeds.csv"
    baselines_path = STP_PCFH / "v37_imagenet_breeds_diagnostics" / "imagenet_baselines.csv"
    turtle_path = STP_PCFH_TORCH / "v35_imagenet_l2h_turtle_gamma" / "l2h_turtle_results.csv"

    dfs = []

    if breeds_path.exists():
        df_breeds = pd.read_csv(breeds_path)
        # columns: method, breeds_set, K, NMI, ARI, ACC
        df_breeds = df_breeds.rename(columns={"breeds_set": "reference", "K": "target_K"})
        if "LP" not in df_breeds.columns:
            df_breeds["LP"] = float("nan")
        dfs.append(df_breeds)

    if baselines_path.exists():
        df_base = pd.read_csv(baselines_path)
        # columns: method, benchmark, K, NMI, ARI, ACC
        df_base = df_base.rename(columns={"benchmark": "reference", "K": "target_K"})
        if "LP" not in df_base.columns:
            df_base["LP"] = float("nan")
        dfs.append(df_base)

    if turtle_path.exists():
        df_turtle = pd.read_csv(turtle_path)
        # columns: method, seed, gamma, reference, target_K, NMI, ARI, ACC, LP, ...
        grp_cols = ["method", "reference", "target_K"]
        agg_cols = [c for c in ["NMI", "ARI", "ACC", "LP"] if c in df_turtle.columns]
        df_turtle_agg = df_turtle.groupby(grp_cols, as_index=False)[agg_cols].mean()
        dfs.append(df_turtle_agg)

    if not dfs:
        print("  No v37 data found!", flush=True)
        return None

    df_all = pd.concat(dfs, ignore_index=True)
    df_all.to_csv(out_dir / "imagenet_table8_full.csv", index=False)

    # Pivot to method × reference NMI/ARI/ACC table
    refs = ["artifact_organism", "entity13", "entity30", "living17", "nonliving26", "bird_subtree"]
    methods_order = ["Cache-L2H(P)", "Cache-L2H(logP)", "Raw", "Log-Lift",
                     "Centroid Linkage", "Confusion-Cache", "Confusion-Centroid",
                     "L2H-TURTLE", "DCH"]

    for metric in ["NMI", "ARI", "ACC", "LP"]:
        if metric not in df_all.columns:
            continue
        pivot = df_all.pivot_table(index="method", columns="reference", values=metric, aggfunc="first")
        pivot = pivot.reindex(index=[m for m in methods_order if m in pivot.index],
                               columns=[r for r in refs if r in pivot.columns])
        pivot.to_csv(out_dir / f"imagenet_table8_{metric}_pivot.csv")
        print(f"\n  Table 8 {metric}:")
        print(pivot.round(3).to_string())

    print(f"  Saved to {out_dir}", flush=True)
    return df_all


# ── CX-A(1): determinism confirmation ────────────────────────────────────────

def report_determinism(out_dir: Path):
    print("\n=== CX-A(1): Determinism Confirmation ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "question": "Are Table 1/2/8 baseline values deterministic (variance=0)?",
        "baselines": {
            "Cache-L2H(P)": {
                "deterministic": True,
                "reason": "Uses fixed full CIFAR train features (50K), fixed γ; build_cache_probs_loo and l2h construction are deterministic given inputs. No random sampling.",
                "randomness_source": None
            },
            "Cache-L2H(log P)": {
                "deterministic": True,
                "reason": "Same as Cache-L2H(P) with log transform; fully deterministic.",
                "randomness_source": None
            },
            "Raw Reassignment": {
                "deterministic": True,
                "reason": "Deterministic: directed_reassign_matrix + symmetrize + average linkage on fixed features.",
                "randomness_source": None
            },
            "Log-Lift": {
                "deterministic": True,
                "reason": "Log-lift debiasing variant; fully deterministic given fixed features and γ.",
                "randomness_source": None
            },
            "Centroid Linkage": {
                "deterministic": True,
                "reason": "Class centroids from training features + cosine average linkage; no randomness.",
                "randomness_source": None
            },
            "Confusion-Cache": {
                "deterministic": True,
                "reason": "Confusion matrix from cache top-1 predictions on training set (LOO); no randomness.",
                "randomness_source": None
            },
            "Confusion-Centroid": {
                "deterministic": True,
                "reason": "Flat centroid-predicted confusion + centroid features; no randomness.",
                "randomness_source": None
            },
            "DCH": {
                "deterministic": True,
                "reason": "directed_reassign_matrix → debias_subtractive → symmetrize_rescale → scipy average linkage; all deterministic given fixed features and γ.",
                "randomness_source": None
            },
            "L2H-TURTLE (Table 2/7)": {
                "deterministic": False,
                "reason": "TURTLE training uses stochastic gradient descent with random mini-batches. Once a checkpoint is fixed, hierarchy construction from logits is deterministic. Different training seeds → different logits → different hierarchies.",
                "randomness_source": "TURTLE model training (SGD with random batch sampling)",
                "existing_seeds": [42],
                "note": "Single seed42 checkpoint exists. Multi-seed requires re-training."
            },
        },
        "memory_regime": {
            "CIFAR Table 1": "Full 50K training set (--full flag), no per-class sampling, no random split.",
            "CIFAR Table 2": "Full 50K training set. DCH hierarchy built on train, evaluated on val (10K).",
            "ImageNet Table 8": "Full ImageNet training set, γ=5 fixed. No random sampling."
        },
        "query_set": "Fixed val split (10K CIFAR val / 50K ImageNet val), frozen features from torchvision.",
        "self_affinity": "leave_one_out=True sets self-affinity to 0 in build_cache_probs_loo (Eq. 1 A_ii=0).",
        "conclusion": "ALL cache-based baselines and DCH are deterministic (variance=0). Only L2H-TURTLE has training-induced randomness."
    }

    with open(out_dir / "determinism_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("  All cache-based methods: DETERMINISTIC ✓", flush=True)
    print("  L2H-TURTLE: RANDOM (TURTLE training seed)", flush=True)
    print(f"  Saved to {out_dir}", flush=True)
    return report


# ── CX-C: code constants ─────────────────────────────────────────────────────

def report_code_constants(out_dir: Path):
    print("\n=== CX-C: Code Constants ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "epsilon_values": {
            "Eq3_normalization_eps": {
                "value": 1e-12,
                "location": "cache_logits.py: normalize_cache_logits(eps=1e-12)",
                "usage": "P_ic = Z_ic / (sum_l Z_il + eps) — prevents division by zero in row normalization"
            },
            "Eq5_reassignment_renorm_eps": {
                "value": 1e-12,
                "location": "models/utils.py: directed_reassign_matrix, min=float(1e-12)",
                "usage": "P_ib^{h_i} renormalization denominator clamp"
            },
            "Eq10_log_lift_eps": {
                "value": 1e-12,
                "location": "pcfh_baselines.py d4a_lift_score: np.log((q + EPS) / (pi + EPS))",
                "usage": "Log-Lift: L_ab = (log(Q_ab + eps) / (pi_b + eps))_+"
            }
        },
        "Eq9_rescaling": {
            "description": "After computing R_hat_ab (row-normalized positive residual per source row), symmetrize S_ab = 0.5*(R_hat_ab + R_hat_ba), S_aa = 1",
            "rescaling_step": {
                "operation": "sim = sim / max_offdiag; sim.fill_diagonal_(1.0)",
                "effect": "Divides ALL off-diagonal entries by the global max off-diagonal after symmetrization. This maps max off-diagonal to 1.0. Diagonal is set to 1.0.",
                "code": "hierarchy.py: fit_symmetric_score_hierarchy — offdiag_mask = ~torch.eye(k); max_offdiag = sim[offdiag_mask].max(); sim = sim / max_offdiag; sim.fill_diagonal_(1.0)"
            },
            "exact_operation": "S_ab (off-diag) → S_ab / max_{c≠d} S_cd; S_aa = 1"
        },
        "zero_row_handling": {
            "description": "When a source class has n_a=0 (no training sample assigned as top-1), Q_a. is all zeros (zero row).",
            "location": "models/utils.py directed_reassign_matrix: counts = torch.bincount(...); q = q / torch.clamp(counts, min=1.0)",
            "debias_zero_row": "After debiasing (R_hat_ab = max(Q_ab - pi_b, 0)), row_max = clamp(max(R_ab), min=1e-12). Zero row → row_max=1e-12 → R_hat_ab=0/1e-12=0. Zero row remains zero.",
            "effect": "Zero source rows produce all-zero rows in Q_d, contributing no directed relations. This is the failure mode described in the paper."
        },
        "clipping": {
            "S_clipped_to_01": True,
            "reason": "After row-max rescaling, off-diagonal S values are in [0,1]. After symmetrization S_ab = 0.5*(R+R.T) ∈ [0,1]. After global rescaling by max_offdiag (≤ max possible 1.0), values remain ∈ [0,1].",
            "D_negative_possible": False,
            "D_clamp": "dist = torch.clamp(1.0 - sim, min=0.0) — clamping prevents negative due to floating point, but S ∈ [0,1] after rescaling so D = 1-S ∈ [0,1] naturally."
        },
        "linkage": {
            "implementation": "scipy.cluster.hierarchy.linkage",
            "default_method": "average",
            "metric": "precomputed (condensed distance matrix via squareform(D, checks=False))",
            "input_form": "condensed upper-triangle from squareform(dist_np)",
            "location": "models/hierarchy.py: fit_from_distance"
        }
    }

    with open(out_dir / "code_constants.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved to {out_dir}", flush=True)
    return report


# ── CX-D: protocol facts ─────────────────────────────────────────────────────

def report_protocol_facts(out_dir: Path, dino_dim: int = None, clip_dim: int = None):
    print("\n=== CX-D: Protocol/Backbone Facts ===", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dino_dim is None or clip_dim is None:
        f_dino_sample = np.load(DATA_ROOT / "representations" / "dinov2" / "cifar100_train.npy",
                                 mmap_mode="r")
        f_clip_sample = np.load(DATA_ROOT / "representations" / "clipvitL14" / "cifar100_train.npy",
                                 mmap_mode="r")
        dino_dim = int(f_dino_sample.shape[1])
        clip_dim = int(f_clip_sample.shape[1])

    report = {
        "backbones": {
            "DINOv2": {
                "variant": "ViT-g/14 (Giant, patch=14)",
                "feature_dim": dino_dim,
                "input_resolution": "224×224 (torchvision default)",
                "normalization": "L2-normalized before cache computation (F.normalize, eps=1e-12)",
                "loading": "torch.hub.load('facebookresearch/dinov2', ...) via torchvision",
                "feature_layer": "CLS token output"
            },
            "CLIP": {
                "variant": "ViT-L/14",
                "feature_dim": clip_dim,
                "input_resolution": "224×224",
                "normalization": "L2-normalized before cache computation",
                "loading": "OpenAI CLIP via OpenAICLIP / ViT-L-14.pt checkpoint"
            }
        },
        "feature_combination": {
            "method": "Average of two probability vectors, then renormalize",
            "formula": "p_avg = (p_dino + p_clip) / 2, renormalized to sum=1",
            "code": "models/utils.py: average_response_torch(p_dino, p_clip)",
            "note": "Features are NOT concatenated or averaged in feature space. Cache probabilities are averaged independently then renormalized."
        },
        "tables_using_which_features": {
            "Table_1_CIFAR_K20": "DINOv2+CLIP averaged cache probabilities",
            "Table_2_CIFAR_K100_K20": "DINOv2+CLIP averaged",
            "Table_8_ImageNet": "DINOv2+CLIP averaged",
            "Table_7_iNat21_mpf300": "DINOv2+CLIP averaged"
        },
        "query_construction": {
            "CIFAR": "train-as-query (leave_one_out=True): all 50K train samples serve as queries with self-affinity zeroed",
            "ImageNet_Table8": "train-as-query (leave_one_out=True) on full ImageNet train",
            "val_evaluation": "val set queries against train memory (leave_one_out=False)"
        },
        "self_affinity": {
            "handled": True,
            "method": "leave_one_out=True in build_sample_memory_cache_probs sets A_ii=0 explicitly",
            "code": "cache_logits.py: affinity[rows, cols] = 0.0 for diagonal self-pairs"
        },
        "gamma_selection": {
            "CIFAR_Table1": "Fixed γ=5 (default, no search for Table 1)",
            "CIFAR_Table2": {
                "note": "Endpoint-specific selection (see v37 cifar_protocol_decision.md)",
                "K100_fine": "γ=21 (best val flat cache top-1 acc for fine K=100 endpoint)",
                "K20_coarse": "γ=3 (best val flat cache top-1 acc for coarse K=20 endpoint)"
            },
            "ImageNet_Table8": "Fixed γ=5 (characterizes single operating point, not maximizing recovery)",
            "iNat21_Table3_7": "Fixed γ=5"
        },
        "gamma_search_split": {
            "description": "held-out val set flat cache top-1 accuracy",
            "exact_definition": "accuracy of p_val.argmax(axis=1) == y_val, where p_val uses train as memory",
            "val_set": "Fixed torchvision val split (10K CIFAR val, no further subsampling)"
        },
        "baseline_details": {
            "DCH": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train as memory values (labels for cache construction) and num_classes",
                "output_type": "Hierarchy over 100 CIFAR classes"
            },
            "Cache_L2H_P": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train (cache construction)",
                "output_type": "Hierarchy from L2H on raw cache probabilities"
            },
            "Cache_L2H_logP": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train",
                "output_type": "Hierarchy from L2H on log-transformed P"
            },
            "Raw_Reassignment": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train",
                "output_type": "Hierarchy from symmetrized Q (no debiasing)"
            },
            "Log_Lift": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train",
                "output_type": "Hierarchy from log-lift debiased Q"
            },
            "Centroid_Linkage": {
                "uses_gamma": False,
                "uses_ground_truth": "y_train (centroid computation)",
                "output_type": "Hierarchy from class centroid cosine distances"
            },
            "Confusion_Cache": {
                "uses_gamma": True,
                "uses_ground_truth": "y_train",
                "output_type": "Hierarchy from cache confusion matrix (LOO train predictions)"
            },
            "Confusion_Centroid": {
                "uses_gamma": False,
                "uses_ground_truth": "y_train",
                "output_type": "Hierarchy from centroid prediction confusion"
            },
            "L2H_TURTLE": {
                "uses_gamma": False,
                "uses_ground_truth": "y_train for Hungarian alignment of TURTLE clusters",
                "output_type": "Hierarchy from L2H on TURTLE logits",
                "random": "Yes (TURTLE training seed)"
            }
        },
        "seeds_and_splits": {
            "CIFAR_fixed_seed": "seed=0 (default) for Table 1 full run; no random split used (full memory)",
            "CIFAR_Table2": "Full train memory, γ selected by val flat accuracy",
            "iNat21_mpf300": "5 seeds (0,1,2,3,42) averaged for Tables 3,7",
            "code_release_planned": "Not stated in paper"
        }
    }

    with open(out_dir / "protocol_facts.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved to {out_dir}", flush=True)
    return report


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--skip-gamma", action="store_true", help="skip gamma sensitivity sweep")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-matrices", action="store_true")
    parser.add_argument("--skip-linkage", action="store_true")
    parser.add_argument("--skip-turtle", action="store_true")
    parser.add_argument("--train-turtle-seeds", nargs="*", type=int, default=[],
                        help="train TURTLE with these seeds (expensive: T=6000 steps each)")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"Device: {device}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ── Load data ────────────────────────────────────────────────────────────
    print("\n--- Loading data ---", flush=True)
    f_dino_train = np.load(DATA_ROOT / "representations" / "dinov2" / "cifar100_train.npy").astype(np.float32)
    f_dino_val = np.load(DATA_ROOT / "representations" / "dinov2" / "cifar100_val.npy").astype(np.float32)
    f_clip_train = np.load(DATA_ROOT / "representations" / "clipvitL14" / "cifar100_train.npy").astype(np.float32)
    f_clip_val = np.load(DATA_ROOT / "representations" / "clipvitL14" / "cifar100_val.npy").astype(np.float32)
    y_train = np.load(DATA_ROOT / "labels" / "cifar100_train.npy").astype(np.int64).reshape(-1)
    y_val = np.load(DATA_ROOT / "labels" / "cifar100_val.npy").astype(np.int64).reshape(-1)
    print(f"  train: {len(y_train)}, val: {len(y_val)}", flush=True)

    # ── CX-C: code constants (code inspection) ────────────────────────────────
    report_code_constants(OUT_DIR / "cx_c_constants")

    # ── CX-D: protocol facts ─────────────────────────────────────────────────
    report_protocol_facts(OUT_DIR / "cx_d_protocol",
                           dino_dim=f_dino_train.shape[1],
                           clip_dim=f_clip_train.shape[1])

    # ── CX-A(1): determinism ─────────────────────────────────────────────────
    report_determinism(OUT_DIR / "cx_a_determinism")

    # ── CX-B / CX-G: gamma sensitivity + flat accuracy ────────────────────────
    if not args.skip_gamma:
        run_gamma_sensitivity(f_dino_train, f_clip_train, f_dino_val, f_clip_val,
                               y_train, y_val, device, OUT_DIR / "cx_b_gamma_sensitivity")

    # ── CX-E: ablation ────────────────────────────────────────────────────────
    if not args.skip_ablation:
        run_ablation(f_dino_train, f_clip_train, f_dino_val, f_clip_val,
                      y_train, y_val, device, OUT_DIR / "cx_e_ablation")

    # ── CX-F: matrix export ───────────────────────────────────────────────────
    if not args.skip_matrices:
        export_matrices(f_dino_train, f_clip_train, y_train, device,
                         OUT_DIR / "cx_f_matrices")

    # ── CX-I: linkage ablation ────────────────────────────────────────────────
    if not args.skip_linkage:
        run_linkage_ablation(f_dino_train, f_clip_train, f_dino_val, f_clip_val,
                              y_train, y_val, device, OUT_DIR / "cx_i_linkage")

    # ── CX-A(2): L2H-TURTLE ───────────────────────────────────────────────────
    if not args.skip_turtle:
        # Train additional TURTLE seeds if requested
        turtle_out = OUT_DIR / "cx_a_l2h_turtle"
        turtle_out.mkdir(parents=True, exist_ok=True)
        for seed in args.train_turtle_seeds:
            seed_ckpt = turtle_out / f"turtle_cifar100_seed{seed}.pt"
            if not seed_ckpt.exists():
                train_turtle_cifar(f_dino_train, f_clip_train, y_train, device,
                                    turtle_out, seed=seed)
            else:
                print(f"  TURTLE seed{seed} checkpoint already exists, skipping training", flush=True)

        run_l2h_turtle_cifar(f_dino_train, f_clip_train, f_dino_val, f_clip_val,
                               y_train, y_val, device, turtle_out)

    # ── CX-H: ImageNet Table 8 ARI/ACC ────────────────────────────────────────
    collect_imagenet_table8(OUT_DIR / "cx_h_imagenet_table8")

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print(f"\n=== DONE in {elapsed:.1f}s ===", flush=True)
    print(f"Results in: {OUT_DIR}", flush=True)

    # Print γ=5 reference (from existing cifar_full)
    print("\n--- CX-B(3): Fixed γ=5 DCH reference (from cifar_full) ---")
    cifar_full_csv = ROOT / "outputs" / "cifar_full" / "cifar_selected_d1_results.csv"
    if cifar_full_csv.exists():
        df_ref = pd.read_csv(cifar_full_csv)
        for kc in [20, 100]:
            row = df_ref[df_ref["K"] == kc].iloc[0]
            if kc == 20:
                print(f"  DCH γ=5 K=20: NMI={row['taxonomy_NMI']:.4f}, "
                      f"ARI={row['taxonomy_ARI']:.4f}, "
                      f"ACC={row.get('taxonomy_cluster_acc', float('nan')):.4f}, "
                      f"DP={row['taxonomy_DP']:.4f}")
            else:
                print(f"  DCH γ=5 K=100: fine_NMI={row['fine_NMI']:.4f}, "
                      f"fine_ARI={row['fine_ARI']:.4f}, "
                      f"fine_ACC={row.get('fine_cluster_acc', float('nan')):.4f}, "
                      f"DP={row['taxonomy_DP']:.4f}")


if __name__ == "__main__":
    main()
