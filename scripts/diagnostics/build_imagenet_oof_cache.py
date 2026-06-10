#!/usr/bin/env python3
"""Build one ImageNet train-OOF cache fold for a selected gamma."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.registry import get_dataset  # noqa: E402
from models.cache_logits import build_sample_memory_cache_probs_gamma_grid  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--gamma", type=float, default=20.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--memory-batch-size", type=int, default=65536)
    return parser.parse_args()


def stratified_kfold_indices(labels: np.ndarray, n_splits: int = 5, seed: int = 0) -> list[np.ndarray]:
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_splits)]
    for cls in np.unique(labels):
        shuffled = np.flatnonzero(labels == cls)
        shuffled = shuffled.copy()
        rng.shuffle(shuffled)
        for pos, value in enumerate(shuffled):
            folds[pos % n_splits].append(int(value))
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = get_dataset("imagenet")
    y_train, _ = dataset.load_labels(args.data_root)
    hold = stratified_kfold_indices(y_train)[args.fold]
    fit = np.setdiff1d(np.arange(len(y_train), dtype=np.int64), hold, assume_unique=True)
    for rep, short in (("dinov2", "dino"), ("clipvitL14", "clip")):
        out = args.out_dir / f"oof_cache_fold{args.fold}_{short}_g{args.gamma:g}.npy"
        if out.exists():
            print(f"exists: {out}", flush=True)
            continue
        train, _ = dataset.load_rep(rep, args.data_root)
        result = build_sample_memory_cache_probs_gamma_grid(
            train[hold],
            train[fit],
            y_train[fit],
            [args.gamma],
            k=dataset.num_classes,
            block_size=args.block_size,
            memory_batch_size=args.memory_batch_size,
            leave_one_out=False,
            device=args.device,
            dtype=torch.float32,
        )[args.gamma]
        np.save(out, result.numpy())
        print(f"saved {out} {tuple(result.shape)}", flush=True)
        del result, train
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
