#!/usr/bin/env python3
"""Train seed-0 ImageNet TURTLE and evaluate a class-aligned L2H hierarchy."""

from __future__ import annotations

import argparse
import hashlib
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
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data.registry import get_dataset  # noqa: E402
from scripts.diagnostics.evaluate_gamma_audits import (  # noqa: E402
    IMAGE_REFERENCES,
    eval_image_hierarchy,
    image_references,
)

EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--T", type=int, default=6000)
    parser.add_argument("--M", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=10000)
    parser.add_argument("--turtle-gamma", type=float, default=10.0)
    parser.add_argument("--inner-lr", type=float, default=0.001)
    parser.add_argument("--outer-lr", type=float, default=0.001)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument("--eval-every", type=int, default=200)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_encoders(dims: list[int], k: int, device: str) -> list[nn.Module]:
    return [nn.utils.weight_norm(nn.Linear(dim, k)).to(device) for dim in dims]


@torch.no_grad()
def infer_logits(
    encoders: list[nn.Module],
    arrays: list[np.ndarray],
    device: str,
    batch_size: int,
    out_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n, k = len(arrays[0]), encoders[0].out_features
    logits = (
        np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, k))
        if out_path is not None
        else np.empty((n, k), dtype=np.float32)
    )
    pred = np.empty(n, dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        blocks = [torch.from_numpy(np.asarray(a[start:end], dtype=np.float32)).to(device) for a in arrays]
        block = torch.stack([encoder(x) for encoder, x in zip(encoders, blocks)]).mean(0).cpu().numpy()
        logits[start:end] = block
        pred[start:end] = block.argmax(axis=1)
    if hasattr(logits, "flush"):
        logits.flush()
    return logits, pred


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    out = np.exp(shifted)
    return out / np.maximum(out.sum(axis=1, keepdims=True), EPS)


def l2h_steps(logits: np.ndarray, batch_size: int) -> list[tuple[frozenset[int], frozenset[int]]]:
    k = logits.shape[1]
    groups = [frozenset([cluster]) for cluster in range(k)]
    assignments = np.empty(len(logits), dtype=np.int32)
    confidence = np.empty(len(logits), dtype=np.float32)
    for start in range(0, len(logits), batch_size):
        probs = softmax_numpy(np.asarray(logits[start : start + batch_size], dtype=np.float32))
        assignments[start : start + len(probs)] = probs.argmax(axis=1)
        confidence[start : start + len(probs)] = probs.max(axis=1)
    scores = np.array(
        [confidence[assignments == c].mean() if np.any(assignments == c) else np.inf for c in range(k)]
    )
    rows_by_cluster = [np.flatnonzero(assignments == c) for c in range(k)]
    steps = []
    for _ in range(k - 1):
        source = min(groups, key=lambda group: (float(np.sum(scores[list(group)])), tuple(sorted(group))))
        source_rows = np.concatenate([rows_by_cluster[c] for c in source])
        mass = np.zeros(k, dtype=np.float64)
        for start in range(0, len(source_rows), batch_size):
            idx = source_rows[start : start + batch_size]
            block = np.asarray(logits[idx], dtype=np.float32).copy()
            block[:, list(source)] = -np.inf
            probs = softmax_numpy(block)
            dest_leaf = probs.argmax(axis=1)
            np.add.at(mass, dest_leaf, probs[np.arange(len(probs)), dest_leaf].astype(np.float64))
        dest = max(
            (group for group in groups if group != source),
            key=lambda group: (float(np.mean(mass[list(group)])), tuple(-v for v in sorted(group))),
        )
        steps.append((source, dest))
        groups = [group for group in groups if group not in (source, dest)] + [source | dest]
        if len(steps) % 50 == 0:
            print(f"L2H merges completed: {len(steps)}/{k - 1}", flush=True)
    return steps


def steps_to_hierarchy(steps: list[tuple[frozenset[int], frozenset[int]]]):
    from models.hierarchy import Eval_Hierarchy

    groups = [frozenset([i]) for i in range(1000)]
    snapshots = {1000: [(i,) for i in range(1000)]}
    for source, dest in steps:
        groups = [group for group in groups if group not in (source, dest)] + [source | dest]
        snapshots[len(groups)] = sorted(tuple(sorted(group)) for group in groups)
    return Eval_Hierarchy(snapshots=snapshots, method="L2H-TURTLE", k_leaf=1000)


def cluster_to_class_permutation(pred: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    contingency = np.zeros((k, k), dtype=np.int64)
    np.add.at(contingency, (pred, labels), 1)
    cluster, class_id = linear_sum_assignment(-contingency)
    class_to_cluster = np.empty(k, dtype=np.int64)
    class_to_cluster[class_id] = cluster
    return class_to_cluster


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    dataset = get_dataset("imagenet")
    y_train, y_val = dataset.load_labels(args.data_root)
    train_arrays, val_arrays = [], []
    for rep in ("clipvitL14", "dinov2"):
        train, val = dataset.load_rep(rep, args.data_root)
        train_arrays.append(train)
        val_arrays.append(val)
    dims = [array.shape[1] for array in train_arrays]
    encoders = build_encoders(dims, 1000, args.device)
    optimizer = torch.optim.Adam(
        sum([list(encoder.parameters()) for encoder in encoders], []),
        lr=args.outer_lr,
        betas=(0.9, 0.999),
    )
    history = []
    started = time.time()
    for iteration in range(args.T):
        chosen = np.random.choice(len(y_train), size=min(args.batch_size, len(y_train)), replace=False)
        blocks = [
            torch.from_numpy(np.asarray(array[chosen], dtype=np.float32)).to(args.device)
            for array in train_arrays
        ]
        spaces = [F.softmax(encoder(block), dim=1) for encoder, block in zip(encoders, blocks)]
        labels = torch.stack(spaces).mean(0)
        inner_models = [nn.Linear(dim, 1000).to(args.device) for dim in dims]
        inner_opt = torch.optim.Adam(sum([list(model.parameters()) for model in inner_models], []), lr=args.inner_lr)
        for _ in range(args.M):
            inner_opt.zero_grad()
            loss = sum(F.cross_entropy(model(block), labels.detach()) for model, block in zip(inner_models, blocks))
            loss.backward()
            inner_opt.step()
        optimizer.zero_grad()
        pred_error = sum(F.cross_entropy(model(block).detach(), labels) for model, block in zip(inner_models, blocks))
        entropy = sum(torch.special.entr(space.mean(0)).sum() for space in spaces)
        objective = pred_error - args.turtle_gamma * entropy
        objective.backward()
        optimizer.step()
        if (iteration + 1) % args.eval_every == 0 or iteration + 1 == args.T:
            _, val_pred = infer_logits(encoders, val_arrays, args.device, args.eval_batch_size)
            row = {
                "iteration": iteration + 1,
                "clusters_found": int(len(np.unique(val_pred))),
                "val_cluster_to_class_acc": float(np.mean(val_pred == y_val)),
                "elapsed_seconds": time.time() - started,
            }
            history.append(row)
            print(json.dumps(row), flush=True)
    for encoder in encoders:
        nn.utils.remove_weight_norm(encoder)
    torch.save({f"phi{i + 1}": encoder.state_dict() for i, encoder in enumerate(encoders)}, args.out_dir / "turtle_checkpoint.pt")
    pd.DataFrame(history).to_csv(args.out_dir / "turtle_training_history.csv", index=False)

    train_logits, train_pred = infer_logits(
        encoders, train_arrays, args.device, args.eval_batch_size, args.out_dir / "turtle_train_logits.npy"
    )
    class_to_cluster = cluster_to_class_permutation(train_pred, y_train, 1000)
    aligned_logits = np.lib.format.open_memmap(
        args.out_dir / "turtle_train_logits_class_aligned.npy",
        mode="w+",
        dtype=np.float32,
        shape=train_logits.shape,
    )
    for start in range(0, len(train_logits), args.eval_batch_size):
        aligned_logits[start : start + args.eval_batch_size] = np.asarray(
            train_logits[start : start + args.eval_batch_size]
        )[:, class_to_cluster]
    aligned_logits.flush()
    hierarchy = steps_to_hierarchy(l2h_steps(aligned_logits, args.eval_batch_size))
    refs = image_references(args.legacy_root)
    results = pd.DataFrame(eval_image_hierarchy("L2H-TURTLE", hierarchy, refs, np.nan))
    results.insert(1, "seed", args.seed)
    results["feature_backbone"] = "TURTLE over frozen DINOv2+CLIP-ViT/L14 features"
    results["class_order_hash"] = hashlib.sha256(np.arange(1000, dtype=np.int64).tobytes()).hexdigest()
    results["notes"] = "Unsupervised TURTLE clusters aligned bijectively to ImageNet classes on train labels before official L2H sum aggregation."
    results.to_csv(args.out_dir / "l2h_turtle_results.csv", index=False)
    protocol = {
        "seed": args.seed,
        "T": args.T,
        "M": args.M,
        "batch_size": args.batch_size,
        "turtle_gamma": args.turtle_gamma,
        "feature_backbone": "frozen DINOv2 + CLIP-ViT/L14, separate TURTLE heads averaged",
        "alignment": "Hungarian bijection from train TURTLE cluster IDs to ImageNet class IDs; logits reordered before L2H",
        "l2h": "official Algorithm 1 sum source aggregation and mean destination aggregation",
        "references": IMAGE_REFERENCES,
    }
    (args.out_dir / "l2h_turtle_protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    print(results.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
