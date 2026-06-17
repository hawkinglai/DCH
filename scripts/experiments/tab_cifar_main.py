#!/usr/bin/env python3
"""Reproduce DCH paper CIFAR-100 experiments (Tables 1, 2, 3, ablation, gamma, linkage).

Uses the current torch-based codebase (src/ modules + building_hierarchy.py).
Outputs CSVs in out_dir/ for each experiment suite.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_HERE = Path(__file__).resolve().parent
_PROJECT = _HERE.parents[1]
sys.path.insert(0, str(_PROJECT / "src"))

from data.cifar import CIFAR100_FINE_TO_COARSE
from data.registry import get_dataset
from data.utils import sample_per_class
from evaluations.eval import eval_partition_generic
from evaluations.metrics import (clustering_acc_hungarian, dendrogram_purity,
                                  leaf_purity, official_dendrogram_purity)
from models.cache_logits import build_sample_memory_cache_probs
from models.hierarchy import (Eval_Hierarchy, fit_symmetric_score_hierarchy,
                               fit_from_distance)
from models.utils import average_response_torch, debias_subtractive, directed_reassign_matrix

EPS = 1e-12
GAMMA_GRID = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 21, 25, 30]


def dir_reassign_np(p: np.ndarray) -> np.ndarray:
    """NumPy directed_reassign_matrix (faster for small data, avoids torch overhead)."""
    n, k = p.shape
    hard = p.argmax(axis=1)
    qr = p.copy()
    qr[np.arange(n), hard] = 0.0
    qr /= np.maximum(qr.sum(axis=1, keepdims=True), EPS)
    q = np.zeros((k, k), dtype=np.float64)
    np.add.at(q, hard, qr.astype(np.float64))
    counts = np.bincount(hard, minlength=k).astype(np.float64)
    q /= np.maximum(counts[:, None], 1.0)
    np.fill_diagonal(q, 0.0)
    return q


def debias_subtractive_np(q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    """NumPy debias_subtractive."""
    out = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(out, 0.0)
    row_max = np.maximum(out.max(axis=1, keepdims=True), EPS)
    out /= row_max
    np.fill_diagonal(out, 0.0)
    return out


def symmetrize_and_rescale(sim: np.ndarray) -> np.ndarray:
    """Symmetrize, then rescale so max off-diagonal = 1."""
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)
    k = sim.shape[0]
    mask = ~np.eye(k, dtype=bool)
    max_od = float(sim[mask].max()) if k > 1 else 0.0
    if max_od > EPS:
        sim = sim / max_od
        np.fill_diagonal(sim, 1.0)
    return sim


def build_dch_hierarchy_np(p_train: np.ndarray, k_grid: list) -> Eval_Hierarchy:
    """Full DCH pipeline in NumPy."""
    q = dir_reassign_np(p_train)
    pi = p_train.mean(axis=0)
    qd = debias_subtractive_np(q, pi)
    sim = symmetrize_and_rescale(qd)
    return fit_symmetric_score_hierarchy(torch.from_numpy(sim), k_grid, "DCH")


def cache_l2h_snapshots(p: np.ndarray, log_source: bool) -> Eval_Hierarchy:
    """Cache-L2H (P or logP): iterative masked reassignment on cache probabilities."""
    n, k = p.shape
    groups = [(i,) for i in range(k)]
    snapshots = {k: [tuple(g) for g in groups]}
    leaf = p.argmax(axis=1)
    confidence = p.max(axis=1)
    if log_source:
        confidence = np.log(np.maximum(confidence, EPS))
    per_leaf_score = np.array(
        [confidence[leaf == c].mean() if np.any(leaf == c) else np.inf for c in range(k)],
        dtype=np.float64,
    )
    rows_by_leaf = [np.flatnonzero(leaf == c) for c in range(k)]
    while len(groups) > 1:
        source = min(groups, key=lambda grp: (float(np.mean(per_leaf_score[list(grp)])), grp))
        source_rows = np.concatenate([rows_by_leaf[c] for c in source])
        mass = np.zeros(k, dtype=np.float64)
        block = np.asarray(p[source_rows], dtype=np.float32).copy()
        block[:, list(source)] = 0.0
        block /= np.maximum(block.sum(axis=1, keepdims=True), EPS)
        dest_leaf = block.argmax(axis=1)
        np.add.at(mass, dest_leaf, block[np.arange(len(block)), dest_leaf].astype(np.float64))
        dest = max(
            (g for g in groups if g != source),
            key=lambda grp: (float(np.mean(mass[list(grp)])), tuple(-v for v in grp)),
        )
        groups = [g for g in groups if g not in (source, dest)]
        groups.append(tuple(sorted(source + dest)))
        groups.sort()
        snapshots[len(groups)] = [tuple(g) for g in groups]
    snapshots[k] = [(i,) for i in range(k)]
    name = "Cache-L2H(logP)" if log_source else "Cache-L2H(P)"
    return Eval_Hierarchy(snapshots=snapshots, method=name, k_leaf=k)


def log_lift_score(q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    out = np.maximum(np.log((q + EPS) / (pi[None, :] + EPS)), 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def centroid_linkage_hierarchy(f_train: np.ndarray, y_train: np.ndarray,
                                 k_grid: list) -> Eval_Hierarchy:
    """Centroid Linkage: cosine distance between class-mean features."""
    k = int(y_train.max() + 1)
    centroids = np.zeros((k, f_train.shape[1]), dtype=np.float32)
    counts = np.bincount(y_train, minlength=k)
    np.add.at(centroids, y_train, f_train)
    centroids = centroids / np.maximum(counts[:, None], 1)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.maximum(norms, EPS)
    sim = centroids @ centroids.T
    return fit_symmetric_score_hierarchy(torch.from_numpy(sim), k_grid, "Centroid Linkage")


def confusion_cache_hierarchy(y_true: np.ndarray, y_pred: np.ndarray,
                                k: int, k_grid: list) -> Eval_Hierarchy:
    mat = np.zeros((k, k), dtype=np.float64)
    np.add.at(mat, (y_true, y_pred), 1.0)
    row = mat / np.maximum(mat.sum(axis=1, keepdims=True), EPS)
    return fit_symmetric_score_hierarchy(torch.from_numpy(row), k_grid, "Confusion-Cache")


def confusion_centroid_hierarchy(f_train: np.ndarray, y_train: np.ndarray,
                                   k_grid: list) -> Eval_Hierarchy:
    """Confusion-Centroid: centroid prediction confusion then hierarchy."""
    k = int(y_train.max() + 1)
    centroids = np.zeros((k, f_train.shape[1]), dtype=np.float32)
    np.add.at(centroids, y_train, f_train)
    counts = np.bincount(y_train, minlength=k)
    centroids = centroids / np.maximum(counts[:, None], 1)
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = centroids / np.maximum(norms, EPS)
    pred = (f_train @ centroids.T).argmax(axis=1)
    return confusion_cache_hierarchy(y_train, pred, k, k_grid)


def evaluate_k_cut(hierarchy: Eval_Hierarchy, y_val: np.ndarray,
                   leaf_pred: np.ndarray, k: int,
                   coarse_labels: np.ndarray | None = None,
                   coarse_parent: np.ndarray | None = None) -> dict:
    """Evaluate a hierarchy cut.
    coarse_labels: per-sample taxonomy labels (for eval_partition_generic).
    coarse_parent: per-class parent array (for dendrogram_purity, shape=(num_classes,)).
    """
    assigns = hierarchy.assign_from_leaf(leaf_pred, [k])
    pred = assigns[:, 0]
    row = eval_partition_generic(
        y_fine=y_val, pred=pred, k=k, method=hierarchy.method,
        taxonomy_eval_labels=coarse_labels,
    )
    parent_for_dp = coarse_parent if coarse_parent is not None else coarse_labels
    dp = dendrogram_purity(hierarchy.snapshots, parent_for_dp)
    row["DP"] = dp
    dp2 = official_dendrogram_purity(hierarchy.snapshots, y_val, leaf_pred, k)
    row["official_DP"] = dp2 if not np.isnan(dp2) else dp
    return row


def run_table1_dch_only(args):
    """Run building_hierarchy.py at gamma=5, K=20 for DCH row of Table 1."""
    print("\n=== Table 1: CIFAR-100 K=20 (DCH row via building_hierarchy) ===", flush=True)
    dataset = get_dataset("cifar100")
    y_train_all, y_val_all = dataset.load_labels(args.data_root)
    train_idx = np.arange(len(y_train_all))  # full
    val_idx = np.arange(len(y_val_all))
    y_train = y_train_all[train_idx]
    y_val = y_val_all[val_idx]

    xd_train, xd_val = dataset.load_rep("dinov2", args.data_root)
    xc_train, xc_val = dataset.load_rep("clipvitL14", args.data_root)
    xd_train, xd_val = xd_train[train_idx], xd_val[val_idx]
    xc_train, xc_val = xc_train[train_idx], xc_val[val_idx]

    device = args.device
    dtype = torch.float32

    # Build cache at gamma=5
    p_train_dino = build_sample_memory_cache_probs(
        xd_train, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train_clip = build_sample_memory_cache_probs(
        xc_train, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)

    p_val_dino = build_sample_memory_cache_probs(
        xd_val, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val_clip = build_sample_memory_cache_probs(
        xc_val, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    p_train_np = p_train.cpu().numpy()
    p_val_np = p_val.cpu().numpy()

    k_grid = [2, 4, 8, 16, 20, 50, 100]
    k_target = 20
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]
    leaf_pred = p_val_np.argmax(axis=1)

    rows = []

    # DCH
    q = dir_reassign_np(p_train_np)
    pi = p_train_np.mean(axis=0)
    qd = debias_subtractive_np(q, pi)
    sim = symmetrize_and_rescale(qd)
    dch_h = fit_symmetric_score_hierarchy(torch.from_numpy(sim), k_grid, "DCH")
    rows.append(evaluate_k_cut(dch_h, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Cache-L2H(P)
    l2h_p = cache_l2h_snapshots(p_train_np, log_source=False)
    rows.append(evaluate_k_cut(l2h_p, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Cache-L2H(logP)
    l2h_logp = cache_l2h_snapshots(p_train_np, log_source=True)
    rows.append(evaluate_k_cut(l2h_logp, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Raw Reassignment
    sim_raw = symmetrize_and_rescale(q)
    raw_h = fit_symmetric_score_hierarchy(torch.from_numpy(sim_raw), k_grid, "Raw")
    rows.append(evaluate_k_cut(raw_h, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Log-Lift
    q_log = log_lift_score(q, pi)
    sim_log = symmetrize_and_rescale(q_log)
    log_h = fit_symmetric_score_hierarchy(torch.from_numpy(sim_log), k_grid, "Log-Lift")
    rows.append(evaluate_k_cut(log_h, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Centroid Linkage
    # Centroid Linkage: use L2-normalized CPU features (separately per backbone, then concat)
    xd_cpu = xd_train.astype(np.float32)
    xc_cpu = xc_train.astype(np.float32)
    xd_norm = xd_cpu / np.maximum(np.linalg.norm(xd_cpu, axis=1, keepdims=True), EPS)
    xc_norm = xc_cpu / np.maximum(np.linalg.norm(xc_cpu, axis=1, keepdims=True), EPS)
    f_all = np.concatenate([xd_norm, xc_norm], axis=1)
    cent_h = centroid_linkage_hierarchy(f_all, y_train, k_grid)
    rows.append(evaluate_k_cut(cent_h, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Confusion-Cache: use train LOO predictions
    train_pred = p_train_np.argmax(axis=1)
    conf_cache = confusion_cache_hierarchy(y_train, train_pred, 100, k_grid)
    conf_cache.method = "Confusion-Cache"
    rows.append(evaluate_k_cut(conf_cache, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    # Confusion-Centroid: centroid predictions on training data
    conf_cent = confusion_centroid_hierarchy(f_all, y_train, k_grid)
    conf_cent.method = "Confusion-Centroid"
    rows.append(evaluate_k_cut(conf_cent, y_val, leaf_pred, k_target, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE))

    df = pd.DataFrame(rows)
    df = df[["method", "K", "K_effective", "fine_NMI", "fine_ARI", "taxonomy_NMI",
              "taxonomy_ARI", "DP", "official_DP", "fine_LP", "taxonomy_LP"]]
    out_dir = args.out_dir / "table1"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cifar_table1_k20_all_methods.csv", index=False)
    print(df[["method", "taxonomy_NMI", "taxonomy_ARI", "DP"]].to_string(index=False))
    print(f"  Saved to {out_dir}", flush=True)
    return df


def run_table2_ablation(args):
    """Table 2: Component ablation on CIFAR-100 at gamma=5, K=20."""
    print("\n=== Table 2: Component Ablation ===", flush=True)
    dataset = get_dataset("cifar100")
    y_train_all, y_val_all = dataset.load_labels(args.data_root)
    y_train, y_val = y_train_all, y_val_all

    xd_train, xd_val = dataset.load_rep("dinov2", args.data_root)
    xc_train, xc_val = dataset.load_rep("clipvitL14", args.data_root)

    device = args.device
    dtype = torch.float32

    p_train_dino = build_sample_memory_cache_probs(
        xd_train, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train_clip = build_sample_memory_cache_probs(
        xc_train, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)

    p_val_dino = build_sample_memory_cache_probs(
        xd_val, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val_clip = build_sample_memory_cache_probs(
        xc_val, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    p = p_train.cpu().numpy()
    p_val_np = p_val.cpu().numpy()
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]
    leaf_pred = p_val_np.argmax(axis=1)

    q = dir_reassign_np(p)
    pi = p.mean(axis=0)
    k_grid = [2, 4, 8, 16, 20, 50, 100]

    def evaluate_snapshots(name, snapshots):
        h = Eval_Hierarchy(snapshots=snapshots, method=name, k_leaf=100)
        return evaluate_k_cut(h, y_val, leaf_pred, 20, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE)

    variants = []

    # 1. Direct P (no masking): P^T P symmetrize
    sim_ptp = p.T @ p / p.shape[0]
    np.fill_diagonal(sim_ptp, 1.0)
    snap = fit_symmetric_score_hierarchy(torch.from_numpy(sim_ptp), k_grid, "Direct P").snapshots
    variants.append(evaluate_snapshots("Direct P (no masking)", snap))

    # 2. + masking only (Raw)
    sim_raw = symmetrize_and_rescale(q)
    snap = fit_symmetric_score_hierarchy(torch.from_numpy(sim_raw), k_grid, "Raw").snapshots
    variants.append(evaluate_snapshots("+ masking only (Raw)", snap))

    # 3. + masking, log-lift (Log-Lift)
    q_log = log_lift_score(q, pi)
    sim_log = symmetrize_and_rescale(q_log)
    snap = fit_symmetric_score_hierarchy(torch.from_numpy(sim_log), k_grid, "Log-Lift").snapshots
    variants.append(evaluate_snapshots("+ masking, log-lift (Log-Lift)", snap))

    # 4. + masking, no row normalization
    qd_norescale = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(qd_norescale, 0.0)
    sim_norescale = 0.5 * (qd_norescale + qd_norescale.T)
    kk = sim_norescale.shape[0]
    mask = ~np.eye(kk, dtype=bool)
    max_od = float(sim_norescale[mask].max()) if kk > 1 else 0.0
    if max_od > EPS:
        sim_norescale = sim_norescale / max_od
    np.fill_diagonal(sim_norescale, 1.0)
    snap = fit_symmetric_score_hierarchy(torch.from_numpy(sim_norescale), k_grid, "NoRowNorm").snapshots
    variants.append(evaluate_snapshots("+ masking, no row normalization", snap))

    # 5. + masking + debiasing (DCH)
    qd = debias_subtractive_np(q, pi)
    sim_dch = symmetrize_and_rescale(qd)
    snap = fit_symmetric_score_hierarchy(torch.from_numpy(sim_dch), k_grid, "DCH").snapshots
    variants.append(evaluate_snapshots("+ masking + debiasing (DCH)", snap))

    df = pd.DataFrame(variants)
    out_dir = args.out_dir / "table2"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cifar_ablation_k20.csv", index=False)
    print(df[["method", "taxonomy_NMI", "taxonomy_ARI", "taxonomy_cluster_acc"]].to_string(index=False))
    print(f"  Saved to {out_dir}", flush=True)
    return df


def run_gamma_sensitivity(args):
    """Gamma sensitivity table (paper appendix)."""
    print("\n=== Gamma Sensitivity ===", flush=True)
    dataset = get_dataset("cifar100")
    y_train_all, y_val_all = dataset.load_labels(args.data_root)
    y_train, y_val = y_train_all, y_val_all

    xd_train, xd_val = dataset.load_rep("dinov2", args.data_root)
    xc_train, xc_val = dataset.load_rep("clipvitL14", args.data_root)

    device = args.device
    dtype = torch.float32
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]

    rows = []
    for gamma in args.gamma_grid or GAMMA_GRID:
        p_train_dino = build_sample_memory_cache_probs(
            xd_train, xd_train, y_train, gamma=float(gamma), k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
        p_train_clip = build_sample_memory_cache_probs(
            xc_train, xc_train, y_train, gamma=float(gamma), k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
        p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)

        p_val_dino = build_sample_memory_cache_probs(
            xd_val, xd_train, y_train, gamma=float(gamma), k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
        p_val_clip = build_sample_memory_cache_probs(
            xc_val, xc_train, y_train, gamma=float(gamma), k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
        p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

        p_np = p_train.cpu().numpy()
        p_val_np = p_val.cpu().numpy()
        flat_acc = float(np.mean(p_val_np.argmax(axis=1) == y_val))

        q = dir_reassign_np(p_np)
        pi = p_np.mean(axis=0)
        qd = debias_subtractive_np(q, pi)
        sim = symmetrize_and_rescale(qd)

        k_grid_full = [2, 4, 8, 16, 20, 50, 100]
        h = fit_symmetric_score_hierarchy(torch.from_numpy(sim), k_grid_full, "DCH")
        leaf_pred = p_val_np.argmax(axis=1)

        row = {"gamma": gamma, "flat_top1_acc": flat_acc}

        for k_cut in [20, 100]:
            r = evaluate_k_cut(h, y_val, leaf_pred, k_cut, coarse_labels if k_cut == 20 else None, coarse_parent=CIFAR100_FINE_TO_COARSE)
            if k_cut == 20:
                row["NMI_K20"] = r["taxonomy_NMI"]
                row["ARI_K20"] = r["taxonomy_ARI"]
                row["ACC_K20"] = r.get("taxonomy_cluster_acc", float("nan"))
            else:
                row["NMI_K100"] = r["fine_NMI"]
                row["ARI_K100"] = r["fine_ARI"]
                row["ACC_K100"] = r.get("fine_cluster_acc", float("nan"))
            row["DP"] = r["DP"]

        rows.append(row)

    df = pd.DataFrame(rows)
    out_dir = args.out_dir / "gamma_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cifar_gamma_sensitivity.csv", index=False)
    print(df.to_string(index=False))
    print(f"  Saved to {out_dir}", flush=True)
    return df


def run_linkage_ablation(args):
    """Linkage ablation for DCH (paper appendix)."""
    print("\n=== Linkage Ablation ===", flush=True)
    dataset = get_dataset("cifar100")
    y_train_all, y_val_all = dataset.load_labels(args.data_root)
    y_train, y_val = y_train_all, y_val_all

    xd_train, xd_val = dataset.load_rep("dinov2", args.data_root)
    xc_train, xc_val = dataset.load_rep("clipvitL14", args.data_root)

    device = args.device
    dtype = torch.float32

    p_train_dino = build_sample_memory_cache_probs(
        xd_train, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train_clip = build_sample_memory_cache_probs(
        xc_train, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=True, device=device, dtype=dtype,
    )
    p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)
    p_val_dino = build_sample_memory_cache_probs(
        xd_val, xd_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val_clip = build_sample_memory_cache_probs(
        xc_val, xc_train, y_train, gamma=5.0, k=100,
        block_size=512, leave_one_out=False, device=device, dtype=dtype,
    )
    p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    p_np = p_train.cpu().numpy()
    p_val_np = p_val.cpu().numpy()
    coarse_labels = CIFAR100_FINE_TO_COARSE[y_val]
    leaf_pred = p_val_np.argmax(axis=1)

    q = dir_reassign_np(p_np)
    pi = p_np.mean(axis=0)
    qd = debias_subtractive_np(q, pi)

    rows = []
    for link_method in ["average", "complete", "single"]:
        sim = symmetrize_and_rescale(qd)
        dist = np.maximum(1.0 - sim, 0.0)
        np.fill_diagonal(dist, 0.0)
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform
        z = linkage(squareform(dist, checks=False), method=link_method)
        labels = fcluster(z, t=20, criterion="maxclust") - 1
        snaps = {20: [tuple(int(c) for c in np.flatnonzero(labels == gid)) for gid in np.unique(labels)]}
        snaps[100] = [(i,) for i in range(100)]
        h = Eval_Hierarchy(snapshots=snaps, method=f"DCH ({link_method})", k_leaf=100)
        r = evaluate_k_cut(h, y_val, leaf_pred, 20, coarse_labels, coarse_parent=CIFAR100_FINE_TO_COARSE)
        r["linkage"] = link_method
        rows.append(r)

    df = pd.DataFrame(rows)
    out_dir = args.out_dir / "linkage_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cifar_linkage_ablation.csv", index=False)
    print(df[["linkage", "taxonomy_NMI", "taxonomy_ARI", "taxonomy_cluster_acc"]].to_string(index=False))
    print(f"  Saved to {out_dir}", flush=True)
    return df


def verify_vs_paper(args):
    """Compare results against paper values."""
    print("\n=== Verify vs Paper ===", flush=True)

    PAPER_TABLE1 = {
        "Cache-L2H(P)": {"NMI": 0.386, "ARI": 0.041, "DP": 0.342},
        "Cache-L2H(logP)": {"NMI": 0.377, "ARI": 0.036, "DP": 0.327},
        "Raw": {"NMI": 0.748, "ARI": 0.453, "DP": 0.650},
        "Log-Lift": {"NMI": 0.757, "ARI": 0.501, "DP": 0.681},
        "Centroid Linkage": {"NMI": 0.424, "ARI": 0.045, "DP": 0.558},
        "Confusion-Cache": {"NMI": 0.743, "ARI": 0.471, "DP": 0.648},
        "Confusion-Centroid": {"NMI": 0.771, "ARI": 0.525, "DP": 0.633},
        "DCH": {"NMI": 0.805, "ARI": 0.631, "DP": 0.728},
    }
    PAPER_TABLE2 = {
        "Direct P (no masking)": {"NMI": 0.294, "ARI": 0.017, "ACC": 0.131},
        "+ masking only (Raw)": {"NMI": 0.748, "ARI": 0.453, "ACC": 0.563},
        "+ masking, log-lift (Log-Lift)": {"NMI": 0.757, "ARI": 0.501, "ACC": 0.544},
        "+ masking, no row normalization": {"NMI": 0.762, "ARI": 0.524, "ACC": 0.572},
        "+ masking + debiasing (DCH)": {"NMI": 0.805, "ARI": 0.631, "ACC": 0.695},
    }

    tolerate = args.tolerance
    report_rows = []

    t1_path = args.out_dir / "table1" / "cifar_table1_k20_all_methods.csv"
    if t1_path.exists():
        df1 = pd.read_csv(t1_path)
        for _, row in df1.iterrows():
            m = row["method"]
            if m in PAPER_TABLE1:
                ref = PAPER_TABLE1[m]
                for metric in ["NMI", "ARI", "DP"]:
                    key = "taxonomy_NMI" if metric == "NMI" else ("taxonomy_ARI" if metric == "ARI" else "DP")
                    actual = row.get(key, float("nan"))
                    expected = ref[metric]
                    delta = abs(actual - expected)
                    ok = delta <= tolerate
                    report_rows.append({
                        "table": "Table 1", "method": m, "metric": metric,
                        "expected": expected, "actual": round(actual, 4),
                        "delta": round(delta, 5), "pass": ok,
                    })

    t2_path = args.out_dir / "table2" / "cifar_ablation_k20.csv"
    if t2_path.exists():
        df2 = pd.read_csv(t2_path)
        for _, row in df2.iterrows():
            m = row["method"]
            if m in PAPER_TABLE2:
                ref = PAPER_TABLE2[m]
                for metric in ["NMI", "ARI", "ACC"]:
                    key = "taxonomy_NMI" if metric == "NMI" else ("taxonomy_ARI" if metric == "ARI" else "taxonomy_cluster_acc")
                    actual = row.get(key, float("nan"))
                    expected = ref[metric]
                    delta = abs(actual - expected)
                    ok = delta <= tolerate
                    report_rows.append({
                        "table": "Table 2", "method": m, "metric": metric,
                        "expected": expected, "actual": round(actual, 4),
                        "delta": round(delta, 5), "pass": ok,
                    })

    df_report = pd.DataFrame(report_rows)
    out_dir = args.out_dir / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    df_report.to_csv(out_dir / "verification_report.csv", index=False)

    passed = df_report["pass"].sum()
    total = len(df_report)
    print(f"\nVerification (tolerance={tolerate}): {passed}/{total} passed")
    failed = df_report[~df_report["pass"]]
    if len(failed):
        print("\nFAILED:")
        print(failed.to_string(index=False))
    print(f"  Saved to {out_dir}", flush=True)
    return df_report


def main():
    parser = argparse.ArgumentParser(description="Reproduce DCH paper CIFAR-100 experiments.")
    parser.add_argument("--data-root", type=Path, default="/home/p2109416/STP-project/PCFH_torch/data",
                        help="DATA_ROOT path")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT / "outputs" / "paper_reproduction",
                        help="Output directory for results")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--gamma-grid", nargs="+", type=float, default=None)
    parser.add_argument("--tolerance", type=float, default=0.03,
                        help="Absolute tolerance for verification (paper default 0.03)")
    parser.add_argument("--skip-table1", action="store_true")
    parser.add_argument("--skip-table2", action="store_true")
    parser.add_argument("--skip-gamma", action="store_true")
    parser.add_argument("--skip-linkage", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"Device: {args.device}, DATA_ROOT: {args.data_root}", flush=True)
    print(f"CUDA available: {torch.cuda.is_available()}, GPU count: {torch.cuda.device_count()}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    if not args.skip_table1:
        run_table1_dch_only(args)
    if not args.skip_table2:
        run_table2_ablation(args)
    if not args.skip_gamma:
        run_gamma_sensitivity(args)
    if not args.skip_linkage:
        run_linkage_ablation(args)

    # Verify
    verify_vs_paper(args)

    elapsed = time.time() - t0
    print(f"\nTotal elapsed: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
