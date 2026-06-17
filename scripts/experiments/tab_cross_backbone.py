#!/usr/bin/env python3
"""Reproduce tab:cross-backbone — DCH on CIFAR-100 with single and fused backbones."""

from __future__ import annotations

import argparse
import sys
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
from evaluations.metrics import dendrogram_purity, leaf_purity, clustering_acc_hungarian
from models.cache_logits import build_sample_memory_cache_probs
from models.hierarchy import (
    Eval_Hierarchy,
    fit_symmetric_score_hierarchy,
    fit_from_distance,
)
from models.utils import average_response_torch, debias_subtractive, directed_reassign_matrix

EPS = 1e-12


def dir_reassign_np(p: np.ndarray) -> np.ndarray:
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
    out = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(out, 0.0)
    row_max = np.maximum(out.max(axis=1, keepdims=True), EPS)
    out /= row_max
    np.fill_diagonal(out, 0.0)
    return out


def symmetrize_and_rescale(sim: np.ndarray) -> np.ndarray:
    sim = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim, 1.0)
    k = sim.shape[0]
    mask = ~np.eye(k, dtype=bool)
    max_od = float(sim[mask].max()) if k > 1 else 0.0
    if max_od > EPS:
        sim = sim / max_od
        np.fill_diagonal(sim, 1.0)
    return sim


def run_dch_backbone(backbone_name: str, *,
                     p_train_np: np.ndarray | None = None,
                     xd_train, xc_train, y_train,
                     xd_val, xc_val, y_val,
                     device, dtype, k_grid):
    """Run DCH with given backbone(s). If single backbone, pass one feature set."""
    from evaluations.metrics import dendrogram_purity

    if p_train_np is not None:
        p_train = torch.from_numpy(p_train_np).float()
        # already computed
    elif xc_train is None:
        # DINO-only
        p_train = build_sample_memory_cache_probs(
            xd_train, xd_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
    elif xd_train is None:
        # CLIP-only
        p_train = build_sample_memory_cache_probs(
            xc_train, xc_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
    else:
        # fused
        p_train_dino = build_sample_memory_cache_probs(
            xd_train, xd_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
        p_train_clip = build_sample_memory_cache_probs(
            xc_train, xc_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=True, device=device, dtype=dtype,
        )
        p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)

    # Validation predictions for flat accuracy
    if xc_val is None:
        p_val = build_sample_memory_cache_probs(
            xd_val, xd_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
    elif xd_val is None:
        p_val = build_sample_memory_cache_probs(
            xc_val, xc_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
    else:
        p_val_dino = build_sample_memory_cache_probs(
            xd_val, xd_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
        p_val_clip = build_sample_memory_cache_probs(
            xc_val, xc_train, y_train, gamma=5.0, k=100,
            block_size=512, leave_one_out=False, device=device, dtype=dtype,
        )
        p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    p_train_np_local = p_train.cpu().numpy()
    p_val_np = p_val.cpu().numpy()
    flat_acc = float(np.mean(p_val_np.argmax(axis=1) == y_val))

    # DCH pipeline
    q = dir_reassign_np(p_train_np_local)
    pi = p_train_np_local.mean(axis=0)
    qd = debias_subtractive_np(q, pi)
    sim = symmetrize_and_rescale(qd)
    hierarchy = fit_symmetric_score_hierarchy(torch.from_numpy(sim), k_grid, backbone_name)

    leaf_pred = p_val_np.argmax(axis=1)
    assigns = hierarchy.assign_from_leaf(leaf_pred, [20])
    pred = assigns[:, 0]
    row = eval_partition_generic(
        y_fine=y_val, pred=pred, k=20, method=backbone_name,
        taxonomy_eval_labels=CIFAR100_FINE_TO_COARSE[y_val],
    )
    dp = dendrogram_purity(hierarchy.snapshots, CIFAR100_FINE_TO_COARSE)
    return {
        "Backbone": backbone_name,
        "Flat Acc": round(flat_acc, 3),
        "K20 NMI": round(row["taxonomy_NMI"], 3),
        "DP": round(dp, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="tab:cross-backbone reproduction")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device
    dtype = torch.float32
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dataset = get_dataset("cifar100")
    y_train, y_val = dataset.load_labels(args.data_root)

    xd_train, xd_val = dataset.load_rep("dinov2", args.data_root)
    xc_train, xc_val = dataset.load_rep("clipvitL14", args.data_root)

    k_grid = [2, 4, 8, 16, 20, 50, 100]

    results = []

    # CLIP-ViT/L14 only
    print("=== CLIP-ViT/L14 only ===", flush=True)
    r = run_dch_backbone("CLIP-ViT/L14",
                         p_train_np=None,
                         xd_train=None, xc_train=xc_train, y_train=y_train,
                         xd_val=None, xc_val=xc_val, y_val=y_val,
                         device=device, dtype=dtype, k_grid=k_grid)
    results.append(r)
    print(f"  Flat Acc={r['Flat Acc']}, K20 NMI={r['K20 NMI']}, DP={r['DP']}", flush=True)

    # DINOv2 only
    print("=== DINOv2 only ===", flush=True)
    r = run_dch_backbone("DINOv2",
                         p_train_np=None,
                         xd_train=xd_train, xc_train=None, y_train=y_train,
                         xd_val=xd_val, xc_val=None, y_val=y_val,
                         device=device, dtype=dtype, k_grid=k_grid)
    results.append(r)
    print(f"  Flat Acc={r['Flat Acc']}, K20 NMI={r['K20 NMI']}, DP={r['DP']}", flush=True)

    # DINOv2+CLIP (fused)
    print("=== DINOv2+CLIP (fused) ===", flush=True)
    r = run_dch_backbone("DINOv2+CLIP",
                         p_train_np=None,
                         xd_train=xd_train, xc_train=xc_train, y_train=y_train,
                         xd_val=xd_val, xc_val=xc_val, y_val=y_val,
                         device=device, dtype=dtype, k_grid=k_grid)
    results.append(r)
    print(f"  Flat Acc={r['Flat Acc']}, K20 NMI={r['K20 NMI']}, DP={r['DP']}", flush=True)

    df = pd.DataFrame(results)
    csv_path = args.out_dir / "cross_backbone_results.csv"
    df.to_csv(csv_path, index=False)

    print(f"\n=== Cross-Backbone Results ===", flush=True)
    print(df.to_string(index=False), flush=True)
    print(f"\nSaved to {args.out_dir}", flush=True)

    # Verify against paper
    PAPER = {
        "CLIP-ViT/L14": {"Flat Acc": 0.670, "K20 NMI": 0.622, "DP": 0.697},
        "DINOv2": {"Flat Acc": 0.903, "K20 NMI": 0.778, "DP": 0.707},
        "DINOv2+CLIP": {"Flat Acc": 0.903, "K20 NMI": 0.805, "DP": 0.727},
    }
    tol = 0.03
    print(f"\n=== Verification (tolerance={tol}) ===", flush=True)
    passed = 0
    for _, row in df.iterrows():
        bb = row["Backbone"]
        ref = PAPER.get(bb, {})
        for metric in ["Flat Acc", "K20 NMI", "DP"]:
            actual = row[metric]
            expected = ref[metric]
            delta = abs(actual - expected)
            ok = delta <= tol
            if ok:
                passed += 1
            flag = "PASS" if ok else "FAIL"
            print(f"  {bb} {metric}: {actual:.3f} vs {expected:.3f} (d={delta:.4f}) {flag}")
    print(f"\n{passed}/9 checks passed", flush=True)


if __name__ == "__main__":
    main()
