#!/usr/bin/env python3
"""Evaluate ImageNet semantic references and iNat21 taxonomy cuts over gamma grids."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.registry import get_dataset  # noqa: E402
from evaluations.metrics import clustering_acc_hungarian, leaf_purity  # noqa: E402
from models.hierarchy import Eval_Hierarchy, fit_symmetric_score_hierarchy  # noqa: E402

EPS = 1e-12
GAMMAS = (1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0)
INAT_LEVELS = {"order": 273, "class": 51, "phylum": 13, "kingdom": 3}
IMAGE_REFERENCES = {
    "artifact_organism": 2,
    "entity13": 13,
    "entity30": 30,
    "living17": 17,
    "nonliving26": 26,
    "bird_subtree": 8,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    image = sub.add_parser("imagenet")
    image.add_argument("--cache-root", type=Path, required=True)
    image.add_argument("--legacy-root", type=Path, required=True)
    image.add_argument("--out-dir", type=Path, required=True)
    inat = sub.add_parser("inat21")
    inat.add_argument("--cache-root", type=Path, required=True)
    inat.add_argument("--data-root", type=Path, required=True)
    inat.add_argument("--out-dir", type=Path, required=True)
    inat.add_argument("--regimes", nargs="+", default=["mpf300", "random315k", "mpf1000", "full"])
    return parser.parse_args()


def load_average(cache_dir: Path, split: str, gamma: float) -> np.ndarray:
    a = np.load(cache_dir / f"{split}_dino_g{gamma:g}.npy", mmap_mode="r")
    b = np.load(cache_dir / f"{split}_clip_g{gamma:g}.npy", mmap_mode="r")
    return (np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)) * np.float32(0.5)


def hard_q_pi(p: np.ndarray, block_size: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, k = p.shape
    hard = np.empty(n, dtype=np.int32)
    counts = np.zeros(k, dtype=np.float64)
    q_sum = np.zeros((k, k), dtype=np.float64)
    pi_sum = np.zeros(k, dtype=np.float64)
    for start in range(0, n, block_size):
        block = np.asarray(p[start : start + block_size], dtype=np.float32)
        rows = block.argmax(axis=1)
        hard[start : start + len(block)] = rows
        pi_sum += block.sum(axis=0, dtype=np.float64)
        reassigned = block.copy()
        reassigned[np.arange(len(block)), rows] = 0.0
        reassigned /= np.maximum(reassigned.sum(axis=1, keepdims=True), EPS)
        np.add.at(q_sum, rows, reassigned.astype(np.float64))
        counts += np.bincount(rows, minlength=k)
    q = q_sum / np.maximum(counts[:, None], 1.0)
    np.fill_diagonal(q, 0.0)
    return q, pi_sum / n, counts


def dch_score(q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    out = np.maximum(q - pi[None, :], 0.0)
    np.fill_diagonal(out, 0.0)
    out /= np.maximum(out.max(axis=1, keepdims=True), EPS)
    return out


def log_lift_score(q: np.ndarray, pi: np.ndarray) -> np.ndarray:
    out = np.maximum(np.log((q + EPS) / (pi[None, :] + EPS)), 0.0)
    np.fill_diagonal(out, 0.0)
    return out


def confusion_hierarchy(y_true: np.ndarray, y_pred: np.ndarray, k: int, all_k: list[int], name: str) -> Eval_Hierarchy:
    mat = np.zeros((k, k), dtype=np.float64)
    np.add.at(mat, (y_true, y_pred), 1.0)
    row = mat / np.maximum(mat.sum(axis=1, keepdims=True), EPS)
    return fit_symmetric_score_hierarchy(row, all_k, name)


def initial_groups(k: int) -> list[tuple[int, ...]]:
    return [(i,) for i in range(k)]


def save_snapshot(snapshots: dict, groups: list[tuple[int, ...]]) -> None:
    snapshots[len(groups)] = [tuple(sorted(group)) for group in groups]


def fit_cache_l2h(p: np.ndarray, log_source: bool) -> Eval_Hierarchy:
    n, k = p.shape
    groups = initial_groups(k)
    snapshots = {}
    save_snapshot(snapshots, groups)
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
        source = min(groups, key=lambda group: (float(np.mean(per_leaf_score[list(group)])), group))
        source_rows = np.concatenate([rows_by_leaf[c] for c in source])
        mass = np.zeros(k, dtype=np.float64)
        for start in range(0, len(source_rows), 8192):
            rows = source_rows[start : start + 8192]
            block = np.asarray(p[rows], dtype=np.float32).copy()
            block[:, list(source)] = 0.0
            block /= np.maximum(block.sum(axis=1, keepdims=True), EPS)
            dest_leaf = block.argmax(axis=1)
            np.add.at(mass, dest_leaf, block[np.arange(len(block)), dest_leaf].astype(np.float64))
        dest = max(
            (group for group in groups if group != source),
            key=lambda group: (float(np.mean(mass[list(group)])), tuple(-v for v in group)),
        )
        groups = [group for group in groups if group not in (source, dest)]
        groups.append(tuple(sorted(source + dest)))
        groups.sort()
        save_snapshot(snapshots, groups)
    return Eval_Hierarchy(snapshots=snapshots, method="Cache-L2H(logP)" if log_source else "Cache-L2H(P)", k_leaf=k)


def snapshot_assignments(snapshots: dict[int, list[tuple[int, ...]]], leaf_ids: np.ndarray, k: int) -> np.ndarray:
    groups = snapshots[int(k)]
    mapping = {leaf: gid for gid, group in enumerate(groups) for leaf in group}
    return np.asarray([mapping[int(leaf)] for leaf in leaf_ids], dtype=np.int32)


def restrict_snapshots(snapshots: dict[int, list[tuple[int, ...]]], leaf_ids: np.ndarray) -> dict[int, list[tuple[int, ...]]]:
    keep = set(int(v) for v in leaf_ids)
    out = {}
    for groups in snapshots.values():
        restricted = sorted({tuple(v for v in group if v in keep) for group in groups} - {()})
        out[len(restricted)] = restricted
    return out


def exact_induced_assignments(snapshots: dict, leaf_ids: np.ndarray, k: int) -> np.ndarray:
    induced = restrict_snapshots(snapshots, leaf_ids)
    if k in induced:
        return snapshot_assignments(induced, leaf_ids, k)
    upper = min(value for value in induced if value > k)
    lower = max(value for value in induced if value < k)
    groups, parents = list(induced[upper]), induced[lower]
    while len(groups) > k:
        candidates = []
        for parent in parents:
            children = [group for group in groups if set(group).issubset(parent)]
            if len(children) >= 2:
                candidates.append((parent, children[0], children[1]))
        _, left, right = min(candidates)
        groups = [group for group in groups if group not in (left, right)]
        groups.append(tuple(sorted(left + right)))
        groups.sort()
    return snapshot_assignments({k: groups}, leaf_ids, k)


def metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    return {
        "NMI": float(normalized_mutual_info_score(y_true, pred)),
        "ARI": float(adjusted_rand_score(y_true, pred)),
        "ACC": clustering_acc_hungarian(y_true, pred),
        "LP": leaf_purity(y_true, pred),
    }


def image_references(legacy_root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    labels = legacy_root / "outputs" / "v15_imagenet_inat21"
    artifact = pd.read_csv(labels / "v15_imagenet_artifact_organism_labels.csv")
    artifact = artifact[artifact["binary_label"].isin(["artifact", "organism"])]
    _, artifact_y = np.unique(artifact["binary_label"], return_inverse=True)
    birds = pd.read_csv(labels / "v15_imagenet_bird_subtree_labels.csv")
    counts = birds["bird_clade"].value_counts()
    birds = birds[birds["bird_clade"].isin(counts[counts >= 2].index)]
    _, bird_y = np.unique(birds["bird_clade"], return_inverse=True)
    protocol = json.loads((legacy_root / "outputs" / "v37_imagenet_breeds_diagnostics" / "protocol.json").read_text())
    refs = {
        "artifact_organism": (artifact["fine_id"].to_numpy(np.int64), artifact_y),
        "bird_subtree": (birds["fine_id"].to_numpy(np.int64), bird_y),
    }
    for name in ("entity13", "entity30", "living17", "nonliving26"):
        info = protocol["breeds_definitions"][name]
        leaves = np.asarray(info["leaf_indices"], dtype=np.int64)
        per_group = len(leaves) // int(info["K"])
        refs[name] = (leaves, np.repeat(np.arange(int(info["K"])), per_group))
    return refs


def eval_image_hierarchy(method: str, hierarchy: Eval_Hierarchy, refs: dict, gamma: float) -> list[dict]:
    rows = []
    for name, k in IMAGE_REFERENCES.items():
        leaves, truth = refs[name]
        pred = snapshot_assignments(hierarchy.snapshots, leaves, k) if name == "artifact_organism" else exact_induced_assignments(hierarchy.snapshots, leaves, k)
        rows.append({"method": method, "gamma": gamma, "reference": name, "target_K": k, **metrics(truth, pred)})
    return rows


def run_imagenet(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    refs = image_references(args.legacy_root)
    flat = pd.read_csv(args.cache_root / "flat_cache_accuracy.csv")
    all_rows = []
    full_k = list(range(1, 1001))
    dataset = get_dataset("imagenet")
    y_train, y_val = dataset.load_labels(ROOT / "data")
    for gamma in GAMMAS:
        print(f"ImageNet gamma={gamma:g}", flush=True)
        p_train = load_average(args.cache_root, "train", gamma)
        p_val = load_average(args.cache_root, "val", gamma)
        q, pi, _ = hard_q_pi(p_train)
        builders = {
            "Raw": lambda: fit_symmetric_score_hierarchy(q, full_k, "Raw"),
            "Log-Lift": lambda: fit_symmetric_score_hierarchy(log_lift_score(q, pi), full_k, "Log-Lift"),
            "DCH": lambda: fit_symmetric_score_hierarchy(dch_score(q, pi), full_k, "DCH"),
            "Confusion-Cache": lambda: confusion_hierarchy(y_val, p_val.argmax(axis=1), 1000, full_k, "Confusion-Cache"),
            "Cache-L2H(P)": lambda: fit_cache_l2h(p_train, False),
            "Cache-L2H(logP)": lambda: fit_cache_l2h(p_train, True),
        }
        for method, builder in builders.items():
            all_rows.extend(eval_image_hierarchy(method, builder(), refs, gamma))
        del p_train, p_val
    results = pd.DataFrame(all_rows)
    results["feature_backbone"] = "DINOv2+CLIP-ViT/L14 cache-response average"
    results["class_order_hash"] = hashlib.sha256(np.arange(1000, dtype=np.int64).tobytes()).hexdigest()
    results["selection_rule"] = "single gamma maximizing held-out flat cache leaf accuracy"
    results["notes"] = "Exact grid; semantic references are evaluation-only."
    results.to_csv(args.out_dir / "imagenet_gamma_grid_results.csv", index=False)
    selected = float(flat.sort_values(["flat_cache_leaf_acc", "gamma"], ascending=[False, True]).iloc[0]["gamma"])
    summary = results[results["gamma"] == selected].copy()
    summary.insert(0, "selected_gamma", selected)
    summary.to_csv(args.out_dir / "imagenet_selected_gamma_summary.csv", index=False)


def run_inat(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = get_dataset("inat21")
    parents = dataset.taxonomy_parent_arrays(args.data_root)
    _, y_val = dataset.load_labels(args.data_root)
    truth = {level: parents[level][y_val] for level in INAT_LEVELS}
    rows = []
    table8 = []
    source_complete = []
    for regime in args.regimes:
        cache_dir = args.cache_root / regime
        for gamma in GAMMAS:
            print(f"iNat21 {regime} gamma={gamma:g}", flush=True)
            p = load_average(cache_dir, "train", gamma)
            q, pi, counts = hard_q_pi(p)
            hierarchy = fit_symmetric_score_hierarchy(dch_score(q, pi), list(INAT_LEVELS.values()), "DCH")
            p_val = load_average(cache_dir, "val", gamma)
            assigns = hierarchy.assign_from_leaf(p_val.argmax(axis=1), list(INAT_LEVELS.values()))
            zero_pct = float(np.mean(counts == 0) * 100.0)
            for col, (level, k) in enumerate(INAT_LEVELS.items()):
                pred = assigns[:, col]
                row = {
                    "regime": regime,
                    "method": "hard source",
                    "gamma": gamma,
                    "taxonomy_level": level,
                    "K_eff": int(len(np.unique(pred))),
                    "zero_source_rows_pct": zero_pct,
                    "selection_rule": "gamma=5 main; flat-cache selected and best-over-gamma are diagnostics",
                    "notes": "Held-out validation-sample taxonomy agreement; exact hard-source DCH.",
                    **metrics(truth[level], pred),
                }
                rows.append(row)
                if regime == "mpf300":
                    table8.append(row)
            del p, p_val
    pd.DataFrame(rows).to_csv(args.out_dir / "gamma_grid_hard_source.csv", index=False)
    pd.DataFrame(table8).to_csv(args.out_dir / "mpf300_table8_dch_gamma.csv", index=False)
    pd.DataFrame(source_complete, columns=list(pd.DataFrame(rows).columns)).to_csv(
        args.out_dir / "source_complete_gamma_severe.csv", index=False
    )


def main() -> None:
    args = parse_args()
    if args.command == "imagenet":
        run_imagenet(args)
    else:
        run_inat(args)


if __name__ == "__main__":
    main()
