#!/usr/bin/env python3
"""Build exact multi-gamma cache probabilities for ImageNet and iNat21 audits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.registry import get_dataset  # noqa: E402
from data.utils import sample_per_class  # noqa: E402
from models.cache_logits import build_sample_memory_cache_probs_gamma_grid  # noqa: E402

DEFAULT_GAMMAS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["imagenet", "inat21"], required=True)
    parser.add_argument("--regime", choices=["full", "mpf300", "mpf1000", "random315k"], required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--gammas", nargs="+", type=float, default=DEFAULT_GAMMAS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--memory-batch-size", type=int, default=65536)
    return parser.parse_args()


def select_indices(dataset: str, regime: str, labels: np.ndarray, seed: int) -> np.ndarray:
    if dataset == "imagenet":
        if regime != "full":
            raise ValueError("ImageNet gamma audit uses the full train split")
        return np.arange(len(labels), dtype=np.int64)
    if regime == "full":
        return np.arange(len(labels), dtype=np.int64)
    if regime == "mpf300":
        return sample_per_class(labels, 300, seed)
    if regime == "mpf1000":
        return sample_per_class(labels, 1000, seed)
    if regime == "random315k":
        rng = np.random.default_rng(seed)
        return np.sort(rng.choice(len(labels), size=315_465, replace=False)).astype(np.int64)
    raise ValueError(regime)


def maybe_subset(array: np.ndarray, indices: np.ndarray) -> np.ndarray:
    if len(indices) == len(array) and np.array_equal(indices, np.arange(len(array), dtype=np.int64)):
        return array
    return np.asarray(array[indices])


def hash_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def save_grid(outputs: dict[float, torch.Tensor], out_dir: Path, split: str, rep: str) -> None:
    for gamma, tensor in outputs.items():
        path = out_dir / f"{split}_{rep}_g{gamma:g}.npy"
        np.save(path, tensor.numpy())
        print(f"saved {path} {tuple(tensor.shape)}", flush=True)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = get_dataset(args.dataset)
    y_train_all, y_val = dataset.load_labels(args.data_root)
    train_idx = select_indices(args.dataset, args.regime, y_train_all, args.seed)
    y_train = y_train_all[train_idx]
    val_idx = np.arange(len(y_val), dtype=np.int64)
    dtype = getattr(torch, args.dtype)
    start = time.time()

    for rep in ("dinov2", "clipvitL14"):
        train_all, val = dataset.load_rep(rep, args.data_root)
        train = maybe_subset(train_all, train_idx)
        for split, query, leave_one_out in (("train", train, True), ("val", val, False)):
            print(
                json.dumps(
                    {
                        "dataset": args.dataset,
                        "regime": args.regime,
                        "rep": rep,
                        "split": split,
                        "query_rows": len(query),
                        "memory_rows": len(train),
                        "gammas": args.gammas,
                    }
                ),
                flush=True,
            )
            outputs = build_sample_memory_cache_probs_gamma_grid(
                query,
                train,
                y_train,
                args.gammas,
                k=dataset.num_classes,
                block_size=args.block_size,
                memory_batch_size=args.memory_batch_size,
                leave_one_out=leave_one_out,
                device=args.device,
                dtype=dtype,
            )
            save_grid(outputs, args.out_dir, split, "dino" if rep == "dinov2" else "clip")
            del outputs
            torch.cuda.empty_cache()

    flat_rows = []
    for gamma in args.gammas:
        dino = np.load(args.out_dir / f"val_dino_g{gamma:g}.npy", mmap_mode="r")
        clip = np.load(args.out_dir / f"val_clip_g{gamma:g}.npy", mmap_mode="r")
        pred = (np.asarray(dino) + np.asarray(clip)).argmax(axis=1)
        flat_rows.append({"gamma": gamma, "flat_cache_leaf_acc": float(np.mean(pred == y_val))})
    pd.DataFrame(flat_rows).to_csv(args.out_dir / "flat_cache_accuracy.csv", index=False)

    protocol = {
        "dataset": args.dataset,
        "regime": args.regime,
        "seed": args.seed,
        "gammas": args.gammas,
        "feature_backbone": "separate DINOv2 and CLIP-ViT/L14 cache responses, averaged after row normalization",
        "train_rows": len(train_idx),
        "val_rows": len(val_idx),
        "train_index_hash": hash_array(train_idx),
        "class_order_hash": hash_array(np.arange(dataset.num_classes, dtype=np.int64)),
        "selection_rule": "single gamma maximizing held-out flat cache leaf accuracy",
        "elapsed_seconds": time.time() - start,
    }
    (args.out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
