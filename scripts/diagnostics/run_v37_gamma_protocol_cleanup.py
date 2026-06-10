#!/usr/bin/env python3
"""Reconcile ImageNet legacy baselines and evaluate iNat21 gamma=20 five seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data.registry import get_dataset  # noqa: E402
from models.hierarchy import Eval_Hierarchy, fit_symmetric_score_hierarchy  # noqa: E402
from scripts.diagnostics.evaluate_gamma_audits import (  # noqa: E402
    IMAGE_REFERENCES,
    INAT_LEVELS,
    confusion_hierarchy,
    dch_score,
    eval_image_hierarchy,
    hard_q_pi,
    image_references,
    load_average,
    metrics,
)

EPS = 1e-12
SEEDS = (0, 1, 2, 3, 42)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    image = sub.add_parser("imagenet")
    image.add_argument("--refactor-cache-dir", type=Path, required=True)
    image.add_argument("--legacy-cache-dir", type=Path, required=True)
    image.add_argument("--legacy-root", type=Path, required=True)
    image.add_argument("--out-dir", type=Path, required=True)

    selected = sub.add_parser("imagenet-selected")
    selected.add_argument("--cache-dir", type=Path, required=True)
    selected.add_argument("--oof-cache-dir", type=Path, required=True)
    selected.add_argument("--legacy-root", type=Path, required=True)
    selected.add_argument("--grid-results", type=Path, required=True)
    selected.add_argument("--l2h-results", type=Path, required=True)
    selected.add_argument("--out-dir", type=Path, required=True)
    selected.add_argument("--gamma", type=float, default=20.0)

    inat = sub.add_parser("inat")
    inat.add_argument("--cache-root", type=Path, required=True)
    inat.add_argument("--data-root", type=Path, required=True)
    inat.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


def hash_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def legacy_average(cache_dir: Path, prefix: str, gamma: float = 5.0) -> np.ndarray:
    dino = np.load(cache_dir / f"{prefix}_dino_g{gamma:g}.npy", mmap_mode="r")
    clip = np.load(cache_dir / f"{prefix}_clip_g{gamma:g}.npy", mmap_mode="r")
    return (np.asarray(dino, dtype=np.float32) + np.asarray(clip, dtype=np.float32)) * np.float32(0.5)


def save_snapshot(snapshots: dict[int, list[tuple[int, ...]]], groups: list[tuple[int, ...]]) -> None:
    snapshots[len(groups)] = [tuple(sorted(group)) for group in groups]


def fit_cache_l2h_legacy(p_train: np.ndarray, method: str = "Cache-L2H(P), legacy-faithful") -> Eval_Hierarchy:
    """Exact legacy insertion-order behavior from pcfh.cache_hierarchy.fit_cache_l2h_style."""
    p_train = np.asarray(p_train, dtype=np.float32)
    _, k = p_train.shape
    groups = [(i,) for i in range(k)]
    snapshots: dict[int, list[tuple[int, ...]]] = {}
    save_snapshot(snapshots, groups)
    leaf_assign = p_train.argmax(axis=1)
    conf = p_train.max(axis=1)
    # These per-leaf values are invariant across merges. Precomputing them
    # preserves the legacy means and insertion-order ties without its O(K^2 N)
    # repeated scans.
    leaf_source_score = {
        c: float(conf[leaf_assign == c].mean()) if np.any(leaf_assign == c) else None
        for c in range(k)
    }

    while len(groups) > 1:
        source_score = {}
        for group in groups:
            vals = [leaf_source_score[c] for c in group if leaf_source_score[c] is not None]
            source_score[group] = float(np.mean(vals)) if vals else float("inf")
        source = min(source_score, key=source_score.get)
        idx = np.isin(leaf_assign, np.asarray(source, dtype=np.int64))
        if not idx.any():
            dest = [group for group in groups if group != source][0]
        else:
            p_sub = p_train[idx].copy()
            p_sub[:, list(source)] = 0.0
            p_sub /= np.maximum(p_sub.sum(axis=1, keepdims=True), EPS)
            reassign = p_sub.argmax(axis=1)
            reconf = p_sub.max(axis=1)
            mass = np.zeros(k, dtype=np.float64)
            np.add.at(mass, reassign, reconf)
            related = {group: float(np.mean([mass[c] for c in group])) for group in groups if group != source}
            dest = max(related, key=related.get)
        groups = [group for group in groups if group not in (source, dest)]
        groups.append(tuple(sorted(source + dest)))
        groups.sort()
        save_snapshot(snapshots, groups)
        if len(groups) % 100 == 0:
            print(f"{method}: K={len(groups)}", flush=True)
    return Eval_Hierarchy(snapshots=snapshots, method=method, k_leaf=k)


def load_hierarchy(path: Path, method: str) -> Eval_Hierarchy:
    raw = json.loads(path.read_text())
    snapshots = {
        int(k): [tuple(int(v) for v in group) for group in groups]
        for k, groups in raw["snapshots"].items()
    }
    return Eval_Hierarchy(snapshots=snapshots, method=method, k_leaf=int(raw["k_leaf"]))


def normalized_groups(groups: list[tuple[int, ...]]) -> tuple[tuple[int, ...], ...]:
    return tuple(sorted(tuple(sorted(int(v) for v in group)) for group in groups))


def hierarchy_agreement(left: Eval_Hierarchy, right: Eval_Hierarchy) -> dict[str, object]:
    common = sorted(set(left.snapshots) & set(right.snapshots), reverse=True)
    differing = [k for k in common if normalized_groups(left.snapshots[k]) != normalized_groups(right.snapshots[k])]
    return {
        "common_snapshot_count": len(common),
        "matching_snapshot_count": len(common) - len(differing),
        "first_divergent_merge_k": max(differing) if differing else None,
        "all_common_snapshots_match": not differing,
    }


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


def legacy_oof_confusion(
    cache_dir: Path, y_train: np.ndarray, k: int = 1000, gamma: float = 5.0
) -> tuple[np.ndarray, dict[str, object]]:
    folds = stratified_kfold_indices(y_train, n_splits=5, seed=0)
    confusion = np.zeros((k, k), dtype=np.float64)
    fold_rows = []
    for fold_id, hold in enumerate(folds):
        p = legacy_average(cache_dir, f"oof_cache_fold{fold_id}", gamma)
        if len(p) != len(hold):
            raise ValueError(f"fold {fold_id}: cache rows {len(p)} != expected hold rows {len(hold)}")
        pred = p.argmax(axis=1)
        np.add.at(confusion, (y_train[hold], pred), 1.0)
        fold_rows.append({"fold": fold_id, "rows": len(hold), "hold_hash": hash_array(hold)})
    return confusion, {"folds": fold_rows, "total_rows": int(confusion.sum())}


def hierarchy_from_confusion(confusion: np.ndarray, method: str) -> Eval_Hierarchy:
    row = confusion / np.maximum(confusion.sum(axis=1, keepdims=True), EPS)
    return fit_symmetric_score_hierarchy(row, list(range(1, 1001)), method)


def eval_variants(variants: dict[str, Eval_Hierarchy], refs: dict) -> pd.DataFrame:
    rows = []
    for variant, hierarchy in variants.items():
        for row in eval_image_hierarchy(variant, hierarchy, refs, 5.0):
            rows.append(row)
    return pd.DataFrame(rows)


def matrix_comparison(left: np.ndarray, right: np.ndarray) -> dict[str, object]:
    delta = np.abs(np.asarray(left, dtype=np.float32) - np.asarray(right, dtype=np.float32))
    return {
        "shape_left": list(left.shape),
        "shape_right": list(right.shape),
        "max_abs_diff": float(delta.max()),
        "mean_abs_diff": float(delta.mean()),
        "argmax_agreement": float(np.mean(left.argmax(axis=1) == right.argmax(axis=1))),
    }


def run_imagenet(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    refs = image_references(args.legacy_root)
    dataset = get_dataset("imagenet")
    y_train, y_val = dataset.load_labels(ROOT / "data")

    legacy_train = legacy_average(args.legacy_cache_dir, "v14_train_loo")
    legacy_val = legacy_average(args.legacy_cache_dir, "v14_val_train_memory")
    refactor_train = load_average(args.refactor_cache_dir, "train", 5.0)
    refactor_val = load_average(args.refactor_cache_dir, "val", 5.0)

    print("Building Cache-L2H(P) variants", flush=True)
    legacy_a0 = load_hierarchy(
        args.legacy_root / "outputs/v15_imagenet_hierarchy_artifacts/A0_hierarchy.json",
        "Cache-L2H(P), legacy artifact",
    )
    cache_legacy_legacy_p = fit_cache_l2h_legacy(legacy_train, "Cache-L2H(P), legacy algorithm + legacy P")

    print("Building Confusion-Cache variants", flush=True)
    oof_conf, oof_protocol = legacy_oof_confusion(args.legacy_cache_dir, y_train)
    confusion_oof = hierarchy_from_confusion(oof_conf, "Confusion-Cache, train OOF")
    confusion_val_legacy = confusion_hierarchy(y_val, legacy_val.argmax(axis=1), 1000, list(range(1, 1001)), "Confusion-Cache, val legacy P")
    confusion_val_refactor = confusion_hierarchy(
        y_val, refactor_val.argmax(axis=1), 1000, list(range(1, 1001)), "Confusion-Cache, val refactor P"
    )
    legacy_confusion = load_hierarchy(
        args.legacy_root / "outputs/v15_imagenet_hierarchy_artifacts/plain_confusion_cache_knn_hierarchy.json",
        "Confusion-Cache, legacy artifact",
    )

    variants = {
        hierarchy.method: hierarchy
        for hierarchy in (
            legacy_a0,
            cache_legacy_legacy_p,
            legacy_confusion,
            confusion_oof,
            confusion_val_legacy,
            confusion_val_refactor,
        )
    }
    print("Evaluating reconciled variants", flush=True)
    table = eval_variants(variants, refs)
    table["class_order_hash"] = hash_array(np.arange(1000, dtype=np.int64))
    table.to_csv(args.out_dir / "imagenet_reconciled_gamma5_table.csv", index=False)

    agreements = {
        "cache_legacy_artifact_vs_legacy_algorithm_legacy_P": hierarchy_agreement(legacy_a0, cache_legacy_legacy_p),
        "confusion_legacy_artifact_vs_train_OOF": hierarchy_agreement(legacy_confusion, confusion_oof),
        "confusion_train_OOF_vs_val_legacy_P": hierarchy_agreement(confusion_oof, confusion_val_legacy),
        "confusion_val_legacy_P_vs_refactor_P": hierarchy_agreement(confusion_val_legacy, confusion_val_refactor),
    }
    cache_reconciled = agreements["cache_legacy_artifact_vs_legacy_algorithm_legacy_P"]["all_common_snapshots_match"]
    confusion_reconciled = agreements["confusion_legacy_artifact_vs_train_OOF"]["all_common_snapshots_match"]
    audit = {
        "cache_input_legacy_vs_refactor": matrix_comparison(legacy_train, refactor_train),
        "val_input_legacy_vs_refactor": matrix_comparison(legacy_val, refactor_val),
        "hierarchy_agreements": agreements,
        "oof_protocol": oof_protocol,
        "class_order_hash": hash_array(np.arange(1000, dtype=np.int64)),
        "reference_leaf_hashes": {name: hash_array(leaves) for name, (leaves, _) in refs.items()},
        "cache_l2h_p_reconciled": bool(cache_reconciled),
        "confusion_cache_reconciled": bool(confusion_reconciled),
    }
    (args.out_dir / "imagenet_reconciliation_details.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    cache_stage = (
        "legacy artifact and legacy-faithful implementation match"
        if cache_reconciled
        else "legacy artifact is not reproduced even by the legacy-faithful implementation"
    )
    confusion_stage = (
        "legacy artifact and train five-fold OOF confusion match"
        if confusion_reconciled
        else "legacy artifact is not reproduced by reconstructed train five-fold OOF confusion"
    )
    md = f"""# ImageNet reproduction mismatch audit

## Result

- `Cache-L2H(P)`: {cache_stage}.
- `Confusion-Cache`: {confusion_stage}.
- Both inputs use class order hash `{audit['class_order_hash']}`.

## Cache-L2H(P)

- Legacy input: averaged `v14_train_loo_{{dino,clip}}_g5.npy`.
- Refactor input: averaged `train_{{dino,clip}}_g5.npy`.
- Input max absolute difference: `{audit['cache_input_legacy_vs_refactor']['max_abs_diff']:.9g}`.
- Input argmax agreement: `{audit['cache_input_legacy_vs_refactor']['argmax_agreement']:.9f}`.
- Legacy source selection recomputes per-class mean confidence and uses insertion-order tie behavior.
- Legacy destination selection uses insertion-order tie behavior.
- Refactor audit added explicit source/destination tuple tie-breaks.
- This source/destination tie-rule difference occurs during hierarchy construction; the input comparison above determines whether there is also a pre-hierarchy cache difference.

## Confusion-Cache

- Legacy rows: train ground-truth labels.
- Legacy columns: five-fold OOF cache predicted labels.
- Legacy confusion is row-normalized, symmetrized, then average-linked.
- Refactor audit used validation ground-truth/predicted labels instead of train OOF predictions.
- Train OOF reconstruction vs validation-confusion first divergent merge K: `{agreements['confusion_train_OOF_vs_val_legacy_P']['first_divergent_merge_k']}`.

## Stage diagnosis

- Cache matrix identity is reported above; hierarchy agreement isolates whether the remaining mismatch begins at input or merge construction.
- Confusion mismatch occurs before hierarchy construction because the sample split/protocol changed from train OOF to validation confusion.
- Evaluation class order and semantic-reference leaf hashes are recorded in `imagenet_reconciliation_details.json`.
"""
    (args.out_dir / "imagenet_reproduction_mismatch_audit.md").write_text(md)

    both = cache_reconciled and confusion_reconciled
    recommendation = f"""# ImageNet reconciliation recommendation

- Cache-L2H(P) reconciled: **{'yes' if cache_reconciled else 'no'}**.
- Confusion-Cache reconciled: **{'yes' if confusion_reconciled else 'no'}**.
- Both rows reconciled: **{'yes' if both else 'no'}**.

{'The gamma=5 legacy protocols are now identified and reproduced. Regenerate every selected-gamma cache-derived row with these exact protocols before replacing the main table.' if both else 'Keep the legacy ImageNet cache-derived rows in the main manuscript. Add only the L2H-TURTLE row; keep selected-gamma results diagnostic until both rows reproduce.'}
"""
    (args.out_dir / "imagenet_reconciliation_recommendation.md").write_text(recommendation)


def run_inat(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = get_dataset("inat21")
    parents = dataset.taxonomy_parent_arrays(args.data_root)
    _, y_val = dataset.load_labels(args.data_root)
    truth = {level: parents[level][y_val] for level in INAT_LEVELS}
    rows = []
    for seed in SEEDS:
        cache_dir = args.cache_root / f"mpf300_seed{seed}"
        p_train = load_average(cache_dir, "train", 20.0)
        q, pi, _ = hard_q_pi(p_train)
        hierarchy = fit_symmetric_score_hierarchy(dch_score(q, pi), list(INAT_LEVELS.values()), "DCH Cut")
        p_val = load_average(cache_dir, "val", 20.0)
        assigns = hierarchy.assign_from_leaf(p_val.argmax(axis=1), list(INAT_LEVELS.values()))
        for col, (level, k) in enumerate(INAT_LEVELS.items()):
            scores = metrics(truth[level], assigns[:, col])
            rows.append(
                {
                    "seed": seed,
                    "level": level,
                    "gamma": 20,
                    **scores,
                }
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "mpf300_gamma20_table8_5seed.csv", index=False)
    summary = frame.groupby("level")[["NMI", "ARI", "ACC", "LP"]].agg(["mean", "std"])
    lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Level & NMI & ARI & ACC & LP \\",
        r"\midrule",
    ]
    for level in INAT_LEVELS:
        vals = summary.loc[level]
        cells = [f"${vals[(metric, 'mean')]:.3f}\\pm{vals[(metric, 'std')]:.3f}$" for metric in ("NMI", "ARI", "ACC", "LP")]
        lines.append(f"{level.title()} & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (args.out_dir / "mpf300_gamma20_table8_5seed_latex.tex").write_text("\n".join(lines) + "\n")
    report = "# mpf300 gamma=20 five-seed DCH Cut\n\n" + summary.to_markdown() + "\n"
    (args.out_dir / "mpf300_gamma20_table8_report.md").write_text(report)


def run_imagenet_selected(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    refs = image_references(args.legacy_root)
    dataset = get_dataset("imagenet")
    y_train, _ = dataset.load_labels(ROOT / "data")
    p_train = load_average(args.cache_dir, "train", args.gamma)
    cache_l2h = fit_cache_l2h_legacy(p_train, f"Cache-L2H(P), gamma={args.gamma:g}")
    oof_conf, _ = legacy_oof_confusion(args.oof_cache_dir, y_train, gamma=args.gamma)
    confusion = hierarchy_from_confusion(oof_conf, f"Confusion-Cache, gamma={args.gamma:g} train OOF")
    replacements = pd.DataFrame(
        eval_image_hierarchy("Cache-L2H(P)", cache_l2h, refs, args.gamma)
        + eval_image_hierarchy("Confusion-Cache", confusion, refs, args.gamma)
    )
    grid = pd.read_csv(args.grid_results)
    selected = grid[(grid["gamma"] == args.gamma) & ~grid["method"].isin(["Cache-L2H(P)", "Confusion-Cache"])].copy()
    legacy_base = pd.read_csv(args.legacy_root / "outputs/v37_imagenet_breeds_diagnostics/imagenet_baselines.csv").rename(
        columns={"benchmark": "reference"}
    )
    legacy_breeds = pd.read_csv(args.legacy_root / "outputs/v37_imagenet_breeds_diagnostics/imagenet_breeds.csv").rename(
        columns={"breeds_set": "reference"}
    )
    constants = pd.concat([legacy_base, legacy_breeds], ignore_index=True)
    constants = constants[constants["method"].isin(["Centroid Linkage", "Confusion-Centroid"])]
    l2h = pd.read_csv(args.l2h_results)
    table = pd.concat([selected, replacements, constants, l2h], ignore_index=True)
    table = table[table["reference"].isin(IMAGE_REFERENCES)].copy()
    table.to_csv(args.out_dir / "imagenet_reconciled_selected_gamma_table.csv", index=False)
    winners = table.loc[table.groupby("reference")["NMI"].idxmax(), ["reference", "method", "NMI"]]
    (args.out_dir / "imagenet_reconciled_selected_gamma_report.md").write_text(
        "# Reconciled selected-gamma ImageNet table\n\n"
        f"- Selected gamma: `{args.gamma:g}`.\n"
        "- Cache-L2H(P) uses legacy insertion-order source/destination selection.\n"
        "- Confusion-Cache uses train five-fold OOF cache predictions.\n"
        "- Column winners:\n"
        + "\n".join(f"  - {row.reference}: {row.method} ({row.NMI:.3f})" for row in winners.itertuples())
        + "\n"
    )


def main() -> None:
    args = parse_args()
    if args.command == "imagenet":
        run_imagenet(args)
    elif args.command == "imagenet-selected":
        run_imagenet_selected(args)
    else:
        run_inat(args)


if __name__ == "__main__":
    main()
