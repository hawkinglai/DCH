#!/usr/bin/env python3
"""Build PCFH hierarchy from cache probabilities.

Usage:
    python building_hierarchy.py --data-root <path> --out-dir <path> [options]
"""

from __future__ import annotations

import argparse
import hashlib  #add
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

from data.registry import available_datasets, get_dataset
from data.utils import sample_per_class
# from evaluations.eval import eval_partition_generic
from evaluations.eval import eval_partition_taxonomy_levels  #update
from evaluations.metrics import dendrogram_purity, official_dendrogram_purity  #update
from models.cache_logits import build_sample_memory_cache_probs
from models.hierarchy import fit_symmetric_score_hierarchy

from models.utils import average_response_torch, debias_subtractive, directed_reassign_matrix

DTYPE_MAP = {
    "float32": torch.float32,
    "float64": torch.float64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

def _resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


# def _first_taxonomy_eval_labels(dataset, y_leaf: np.ndarray, data_root: Path) -> np.ndarray | None:
#     if hasattr(dataset, "taxonomy_eval_labels_by_level"):
#         labels_by_level = dataset.taxonomy_eval_labels_by_level(y_leaf, data_root)
#         return next(iter(labels_by_level.values()), None)
#     return dataset.taxonomy_eval_labels(y_leaf)
#
#
# def _first_taxonomy_parent_array(dataset, data_root: Path) -> np.ndarray | None:
#     if hasattr(dataset, "taxonomy_parent_arrays"):
#         parents_by_level = dataset.taxonomy_parent_arrays(data_root)
#         return next(iter(parents_by_level.values()), None)
#     return dataset.leaf_parent


def _hash_array(array: np.ndarray) -> str:  #add
    """Hash array dtype, shape, and raw bytes for strict cache identity."""
    arr = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(arr.dtype).encode("utf-8"))
    digest.update(json.dumps(list(arr.shape), sort_keys=True).encode("utf-8"))
    digest.update(arr.view(np.uint8))
    return digest.hexdigest()


def _cache_metadata_path(cache_path: Path) -> Path:  #add
    return cache_path.with_suffix(".meta.json")


def _build_cache_metadata(  #add
    *,
    dataset_name: str,
    split: str,
    query_rep: str,
    memory_rep: str,
    gamma: float,
    compute_dtype: torch.dtype,  #add
    num_classes: int,
    leave_one_out: bool,
    x_q: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    query_indices: np.ndarray,
    memory_indices: np.ndarray,
) -> dict:
    return {
        "dataset": str(dataset_name),
        "split": str(split),
        "query_rep": str(query_rep),
        "memory_rep": str(memory_rep),
        "gamma": float(gamma),
        "compute_dtype": str(compute_dtype),  #add
        "num_classes": int(num_classes),
        "leave_one_out": bool(leave_one_out),
        "query_shape": list(np.asarray(x_q).shape),
        "memory_shape": list(np.asarray(x_m).shape),
        "memory_label_shape": list(np.asarray(y_m).shape),
        "memory_label_hash": _hash_array(y_m),
        "query_index_hash": _hash_array(query_indices),
        "memory_index_hash": _hash_array(memory_indices),
        "query_feature_hash": _hash_array(x_q),
        "memory_feature_hash": _hash_array(x_m),
    }


def _read_cache_metadata(meta_path: Path) -> dict | None:  #add
    try:
        return json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _cache_metadata_matches(meta_path: Path, expected_metadata: dict) -> bool:  #add
    actual_metadata = _read_cache_metadata(meta_path)
    return actual_metadata == expected_metadata


def _write_cache_metadata(meta_path: Path, metadata: dict) -> None:  #add
    meta_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def build_cache_probs(
    name: str,
    x_q: np.ndarray,
    x_m: np.ndarray,
    y_m: np.ndarray,
    *,
    dataset_name: str,  #update
    split: str,  #update
    query_rep: str,  #update
    memory_rep: str,  #update
    query_indices: np.ndarray,  #update
    memory_indices: np.ndarray,  #update
    leave_one_out: bool,
    cache_dir: Path,
    gamma: float,
    block_size: int,
    memory_batch_size: int | None,
    device: str,
    dtype: torch.dtype,
    num_classes: int,
) -> torch.Tensor:
    """Load cached probs from disk, or compute and cache them."""
    cache_path = cache_dir / f"{name}.npy"
    meta_path = _cache_metadata_path(cache_path)  #add
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    expected_metadata = _build_cache_metadata(  #add
        dataset_name=dataset_name,
        split=split,
        query_rep=query_rep,
        memory_rep=memory_rep,
        gamma=gamma,
        compute_dtype=dtype,
        num_classes=num_classes,
        leave_one_out=leave_one_out,
        x_q=x_q,
        x_m=x_m,
        y_m=y_m,
        query_indices=query_indices,
        memory_indices=memory_indices,
    )
    expected_cache_shape = (int(np.asarray(x_q).shape[0]), int(num_classes))  #add

    # if cache_path.exists():
    #     return torch.from_numpy(np.load(cache_path))
    if cache_path.exists() and _cache_metadata_matches(meta_path, expected_metadata):  #update
        cached = np.load(cache_path)
        if tuple(cached.shape) == expected_cache_shape:
            return torch.from_numpy(cached)

    probs_tensor = build_sample_memory_cache_probs(
        x_q,
        x_m,
        y_m,
        gamma=gamma,
        k=num_classes,
        block_size=block_size,
        memory_batch_size=memory_batch_size,
        leave_one_out=leave_one_out,
        device=device,
        dtype=dtype,
    )
    probs = probs_tensor.detach().cpu().to(torch.float32).contiguous()
    cache_path.parent.mkdir(parents=True, exist_ok=True)  #update: full runs can outlive temporary cache dirs.
    np.save(cache_path, probs.numpy())
    _write_cache_metadata(meta_path, expected_metadata)  #add

    del probs_tensor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return probs


def main():
    parser = argparse.ArgumentParser(description="Build PCFH hierarchy from cache probabilities")
    parser.add_argument("--dataset", default="cifar100", choices=available_datasets())
    parser.add_argument("--k-grid", nargs="+", type=int, default=None)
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
    dataset = get_dataset(args.dataset)
    k_grid = list(args.k_grid or dataset.default_k_grid)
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
        "dataset": dataset.name,
        "num_classes": dataset.num_classes,
        "k_grid": k_grid,
        "dino_rep": args.dino_rep,
        "clip_rep": args.clip_rep,
    }
    print("config", json.dumps(config, sort_keys=True), flush=True)

    # ---- Load labels and sample ----
    y_train_all, y_val_all = dataset.load_labels(args.data_root)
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
    xd_train_all, xd_val_all = dataset.load_rep(args.dino_rep, args.data_root)
    xc_train_all, xc_val_all = dataset.load_rep(args.clip_rep, args.data_root)
    xd_train = xd_train_all[train_idx]
    xd_val = xd_val_all[val_idx]
    xc_train = xc_train_all[train_idx]
    xc_val = xc_val_all[val_idx]

    # ---- Build cache probabilities ----
    print("building torch cache probabilities", flush=True)
    p_train_dino = build_cache_probs(
        "train_dino", xd_train, xd_train, y_train,
        dataset_name=dataset.name, split="train",  #update
        query_rep=args.dino_rep, memory_rep=args.dino_rep,  #update
        query_indices=train_idx, memory_indices=train_idx,  #update
        leave_one_out=True, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
        num_classes=dataset.num_classes,
    )
    p_train_clip = build_cache_probs(
        "train_clip", xc_train, xc_train, y_train,
        dataset_name=dataset.name, split="train",  #update
        query_rep=args.clip_rep, memory_rep=args.clip_rep,  #update
        query_indices=train_idx, memory_indices=train_idx,  #update
        leave_one_out=True, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
        num_classes=dataset.num_classes,
    )
    p_val_dino = build_cache_probs(
        "val_dino", xd_val, xd_train, y_train,
        dataset_name=dataset.name, split="val",  #update
        query_rep=args.dino_rep, memory_rep=args.dino_rep,  #update
        query_indices=val_idx, memory_indices=train_idx,  #update
        leave_one_out=False, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
        num_classes=dataset.num_classes,
    )
    p_val_clip = build_cache_probs(
        "val_clip", xc_val, xc_train, y_train,
        dataset_name=dataset.name, split="val",  #update
        query_rep=args.clip_rep, memory_rep=args.clip_rep,  #update
        query_indices=val_idx, memory_indices=train_idx,  #update
        leave_one_out=False, cache_dir=cache_dir,
        gamma=args.gamma, block_size=args.block_size,
        memory_batch_size=args.memory_batch_size,
        device=device, dtype=dtype,
        num_classes=dataset.num_classes,
    )

    p_train = average_response_torch(p_train_dino, p_train_clip).to(torch.float32)
    p_val = average_response_torch(p_val_dino, p_val_clip).to(torch.float32)

    # ---- Fit hierarchy ----
    print("fitting selected_D1 hierarchy", flush=True)
    q = directed_reassign_matrix(p_train)
    qd = debias_subtractive(q, p_train)
    hierarchy = fit_symmetric_score_hierarchy(qd, k_grid, "selected_D1")
    assigns = hierarchy.assign_from_leaf(
        p_val.argmax(dim=1).cpu().numpy(), k_grid
    )

    # ---- Evaluate at each K ----
    protocol_stage = "torch_full" if args.full else "torch_smoke"
    # tax_eval_labels = _first_taxonomy_eval_labels(dataset, y_val, args.data_root)
    tax_eval_labels_by_level = dataset.taxonomy_eval_labels_by_level(y_val, args.data_root)  #update
    rows = []
    for col, k in enumerate(k_grid):
        # row = eval_partition_generic(
        #     y_fine=y_val,
        #     pred=assigns[:, col],
        #     k=int(k),
        #     method="selected_D1",
        #     taxonomy_eval_labels=tax_eval_labels,
        # )
        # row.update({
        #     "protocol_stage": protocol_stage,
        #     "split_seed": args.seed,
        #     "selected_by_dev": True,
        #     "method_family": "D1",
        #     "representation": "dino_clip_avg",
        #     "gamma": args.gamma,
        # })
        # rows.append(row)
        tax_rows = eval_partition_taxonomy_levels(  #update
            y_fine=y_val,
            pred=assigns[:, col],
            k=int(k),
            method="selected_D1",
            taxonomy_eval_labels_by_level=tax_eval_labels_by_level,
        )
        for row in tax_rows:  #new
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
    official_dp_by_k = {  #add
        int(k): official_dendrogram_purity(hierarchy.snapshots, y_val, assigns[:, col], int(k))
        for col, k in enumerate(k_grid)
    }
    df["official_DP"] = df["K"].map(official_dp_by_k)  #add
    # leaf_parent = _first_taxonomy_parent_array(dataset, args.data_root)
    # if leaf_parent is not None:
    #     df["taxonomy_DP"] = dendrogram_purity(hierarchy.snapshots, leaf_parent)
    #     taxonomy_cutoff = int(len(np.unique(leaf_parent)))
    #     df["multi_cut_avg_taxonomy_NMI"] = float(df[df["K"] <= taxonomy_cutoff]["taxonomy_NMI"].mean())
    # else:
    #     df["taxonomy_DP"] = np.nan
    #     df["multi_cut_avg_taxonomy_NMI"] = np.nan
    taxonomy_parent_arrays = dataset.taxonomy_parent_arrays(args.data_root)  #update
    taxonomy_dp_by_level = {  #new
        level: dendrogram_purity(hierarchy.snapshots, parent)
        for level, parent in taxonomy_parent_arrays.items()
    }
    if taxonomy_dp_by_level:
        df["taxonomy_DP"] = df["taxonomy_level"].map(taxonomy_dp_by_level)
    else:
        df["taxonomy_DP"] = np.nan

    if taxonomy_parent_arrays:  #new
        df["multi_cut_avg_taxonomy_NMI"] = np.nan
        for level, parent in taxonomy_parent_arrays.items():
            taxonomy_cutoff = int(len(np.unique(parent)))
            mask = (df["taxonomy_level"] == level) & (df["K"] <= taxonomy_cutoff)
            df.loc[df["taxonomy_level"] == level, "multi_cut_avg_taxonomy_NMI"] = float(
                df.loc[mask, "taxonomy_NMI"].mean()
            )
    else:
        df["multi_cut_avg_taxonomy_NMI"] = np.nan

    # ---- Save results ----
    results_path = out_dir / f"{dataset.name}_selected_d1_results.csv"
    df.to_csv(results_path, index=False)

    summary = {
        "elapsed_sec": round(time.time() - t0, 3),
        "results_csv": str(results_path),
        "config": config,
        "k_grid": k_grid,
    }

    summary_path = out_dir / f"{dataset.name}_selected_d1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")

    print("K summary", flush=True)
    print(
        df[
            # ["K", "K_effective", "taxonomy_NMI", "taxonomy_ARI",
            #  "taxonomy_weighted_purity", "taxonomy_DP", "fine_NMI"]
            ["K", "K_effective", "taxonomy_level", "K_taxonomy", "taxonomy_NMI", "taxonomy_ARI",
             "taxonomy_LP", "taxonomy_DP", "fine_LP", "fine_NMI"]  #update
        ].to_string(index=False),
        flush=True,
    )
    print("summary", json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
