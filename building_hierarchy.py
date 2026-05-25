#!/usr/bin/env python3
"""Build PCFH hierarchy from cache probabilities.

Usage:
    python building_hierarchy.py --data-root <path> --out-dir <path> [options]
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
_SRC = _HERE / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data.cifar import CIFAR100_FINE_TO_COARSE, load_labels, load_rep
from data.utils import sample_per_class
from evaluations.eval import eval_partition_generic
from evaluations.metrics import dendrogram_purity
from models.cache_logits import build_sample_memory_cache_logits
from models.hierarchy import fit_symmetric_score_hierarchy

from models.utils import average_response_torch, debias_subtractive, directed_reassign_matrix

DTYPE_MAP = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

K_GRID = [2, 4, 8, 16, 20, 50, 100]

EXPECTED_K20_TAXONOMY_NMI = 0.8047498393372573


def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def build_cache_probs(
    name: str,
    x_q: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    *,
    leave_one_out: bool,
    cache_dir: Path,
    gamma: float,
    block_size: int,
    memory_batch_size: int | None,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Load cached probs from disk, or compute and cache them."""
    cache_path = cache_dir / f"{name}.npy"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    if cache_path.exists():
        return torch.from_numpy(np.load(cache_path))

    z = build_sample_memory_cache_logits(
        x_q,
        x_m,
        y_m,
        gammas=torch.tensor([gamma], dtype=torch.float32),
        k=100,
        block_size=block_size,
        memory_batch_size=memory_batch_size,
        leave_one_out=leave_one_out,
        device=device,
        dtype=dtype,
        if_probs=True,
    )
    p = z[0].detach().cpu().to(torch.float32).contiguous()
    np.save(cache_path, p.numpy())

    del z
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p


def main():
    parser = argparse.ArgumentParser(description="Build PCFH hierarchy from cache probabilities")
    parser.add_argument("--dataset", default="cifar100", choices=["cifar100"])
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64", "float16", "bfloat16"])
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--memory-batch-size", type=int, default=None)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--per-class-train", type=int, default=20)
    parser.add_argument("--per-class-val", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dino-rep", default="dinov2")
    parser.add_argument("--clip-rep", default="clipvitL14")
    args = parser.parse_args()

    if args.full:
        args.per_class_train = 0
        args.per_class_val = 0

    t0 = time.time()
    device = _resolve_device(args.device)
    dtype = DTYPE_MAP[args.dtype]
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    config = {
        "data_root": str(args.data_root),
        "out_dir": str(out_dir),
        "device": device,
        "dtype": args.dtype,
        "gamma": args.gamma,
        "block_size": args.block_size,
        "per_class_train": args.per_class_train,
        "per_class_val": args.per_class_val,
        "seed": args.seed,
        "full": args.full,
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "dataset": args.dataset,
    }
    print("config", json.dumps(config, sort_keys=True), flush=True)

    # ---- Load labels and sample ----
    y_train_all, y_val_all = load_labels(args.data_root)
    train_idx = sample_per_class(y_train_all, args.per_class_train, args.seed)
    val_idx = sample_per_class(y_val_all, args.per_class_val, args.seed + 1)
    y_train = y_train_all[train_idx]
    y_val = y_val_all[val_idx]
    print(
        f"sample train={len(y_train)} val={len(y_val)} "
        f"classes={len(np.unique(y_train))}",
        flush=True,
    )

    # ---- Load features ----
    xd_train_all, xd_val_all = load_rep(args.dino_rep, args.data_root)
    xc_train_all, xc_val_all = load_rep(args.clip_rep, args.data_root)
    xd_train = xd_train_all[train_idx]
    xd_val = xd_val_all[val_idx]
    xc_train = xc_train_all[train_idx]
    xc_val = xc_val_all[val_idx]

    # ---- Build cache probabilities ----
    print("building torch cache probabilities", flush=True)
    p_train_dino = build_cache_probs(
        "train_dino", xd_train, xd_train, y_train,
        leave_one_out=True, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
    )
    p_train_clip = build_cache_probs(
        "train_clip", xc_train, xc_train, y_train,
        leave_one_out=True, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
    )
    p_val_dino = build_cache_probs(
        "val_dino", xd_val, xd_train, y_train,
        leave_one_out=False, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
    )
    p_val_clip = build_cache_probs(
        "val_clip", xc_val, xc_train, y_train,
        leave_one_out=False, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
    )

    p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)
    p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    # ---- Fit hierarchy ----
    print("fitting selected_D1 hierarchy", flush=True)
    q = directed_reassign_matrix(p_train)
    qd = debias_subtractive(q, p_train)
    hierarchy = fit_symmetric_score_hierarchy(qd, K_GRID, "selected_D1")
    assigns = hierarchy.assign_from_leaf(
        p_val.argmax(dim=1).cpu().numpy(), K_GRID
    )

    # ---- Evaluate at each K ----
    protocol_stage = "torch_full" if args.full else "torch_smoke"
    tax_eval_labels = CIFAR100_FINE_TO_COARSE[y_val]
    rows = []
    for col, k in enumerate(K_GRID):
        row = eval_partition_generic(
            y_fine=y_val,
            pred=assigns[:, col],
            k=int(k),
            method="selected_D1",
            taxonomy_eval_labels=tax_eval_labels,
        )
        row.update({
            "protocol_stage": protocol_stage,
            "split_seed": args.seed,
            "selected_by_dev": True,
            "method_family": "D1",
            "representation": "dino_clip_avg",
            "gamma": args.gamma,
        })
        rows.append(row)

    df = pd.DataFrame(rows)
    df["taxonomy_DP"] = dendrogram_purity(hierarchy.snapshots, CIFAR100_FINE_TO_COARSE)
    df["multi_cut_avg_taxonomy_NMI"] = float(
        df[df["K"].isin([2, 4, 8, 16, 20])]["taxonomy_NMI"].mean()
    )

    # ---- Save results ----
    results_path = out_dir / "cifar_selected_d1_results.csv"
    df.to_csv(results_path, index=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 3),
        "results_csv": str(results_path),
    }

    if args.full:
        actual = float(df.loc[df["K"] == 20, "taxonomy_NMI"].iloc[0])
        summary["full_reference"] = {
            "metric": "selected_D1 K20 taxonomy_NMI/coarse_NMI",
            "expected": EXPECTED_K20_TAXONOMY_NMI,
            "actual": actual,
            "delta": actual - EXPECTED_K20_TAXONOMY_NMI,
            "pass_5e-3": abs(actual - EXPECTED_K20_TAXONOMY_NMI) <= 0.005,
        }

    summary_path = out_dir / "cifar_selected_d1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("K summary", flush=True)
    print(
        df[
            ["K", "K_effective", "taxonomy_NMI", "taxonomy_ARI",
             "taxonomy_weighted_purity", "taxonomy_DP", "fine_NMI"]
        ].to_string(index=False),
        flush=True,
    )
    print("summary", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
