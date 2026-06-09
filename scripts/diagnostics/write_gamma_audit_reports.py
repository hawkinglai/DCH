#!/usr/bin/env python3
"""Write paper-facing gamma audit summaries after experiment CSVs exist."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCES = ["artifact_organism", "entity13", "entity30", "living17", "nonliving26", "bird_subtree"]
DISPLAY = {
    "artifact_organism": "Artifact/Org",
    "entity13": "Entity-13",
    "entity30": "Entity-30",
    "living17": "Living-17",
    "nonliving26": "Nonliving-26",
    "bird_subtree": "Bird subtree",
}
METHODS = [
    "Cache-L2H(P)",
    "Cache-L2H(logP)",
    "Raw",
    "Log-Lift",
    "Centroid Linkage",
    "Confusion-Cache",
    "Confusion-Centroid",
    "DCH",
    "L2H-TURTLE",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imagenet-dir", type=Path, required=True)
    parser.add_argument("--inat-dir", type=Path, required=True)
    parser.add_argument("--legacy-root", type=Path, required=True)
    parser.add_argument("--cifar-best", type=Path, required=True)
    return parser.parse_args()


def legacy_imagenet(legacy_root: Path) -> pd.DataFrame:
    root = legacy_root / "outputs" / "v37_imagenet_breeds_diagnostics"
    base = pd.read_csv(root / "imagenet_baselines.csv").rename(columns={"benchmark": "reference"})
    breeds = pd.read_csv(root / "imagenet_breeds.csv").rename(columns={"breeds_set": "reference"})
    return pd.concat([base, breeds], ignore_index=True)


def latex_table(table: pd.DataFrame, selected_gamma: float) -> str:
    winners = {ref: table.loc[table["reference"] == ref, "NMI"].max() for ref in REFERENCES}
    lines = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        "Method & " + " & ".join(DISPLAY[ref] for ref in REFERENCES) + r" \\",
        r"\midrule",
    ]
    for method in METHODS:
        row = table[table["method"] == method].set_index("reference")
        cells = []
        for ref in REFERENCES:
            value = float(row.loc[ref, "NMI"])
            text = f"{value:.3f}"
            if np.isclose(value, winners[ref]):
                text = rf"\textbf{{{text}}}"
            cells.append(text)
        lines.append(method.replace("Cache-L2H(P)", r"Cache-L2H ($P$)").replace("Cache-L2H(logP)", r"Cache-L2H ($\log P$)") + " & " + " & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", f"% cache-derived rows use flat-cache-selected gamma={selected_gamma:g}; gamma-independent rows are unchanged."])
    return "\n".join(lines) + "\n"


def write_imagenet(args: argparse.Namespace) -> None:
    grid = pd.read_csv(args.imagenet_dir / "imagenet_gamma_grid_results.csv")
    flat = pd.read_csv(args.imagenet_dir / "cache_grid" / "full" / "flat_cache_accuracy.csv")
    selected_gamma = float(flat.sort_values(["flat_cache_leaf_acc", "gamma"], ascending=[False, True]).iloc[0]["gamma"])
    selected = grid[grid["gamma"] == selected_gamma].copy()
    legacy = legacy_imagenet(args.legacy_root)
    constants = legacy[legacy["method"].isin(["Centroid Linkage", "Confusion-Centroid"])].copy()
    constants["gamma"] = np.nan
    l2h = pd.read_csv(args.imagenet_dir / "l2h_turtle_results.csv")
    table = pd.concat([selected, constants, l2h], ignore_index=True)
    table = table[table["method"].isin(METHODS) & table["reference"].isin(REFERENCES)]
    table["method"] = pd.Categorical(table["method"], METHODS, ordered=True)
    table["reference"] = pd.Categorical(table["reference"], REFERENCES, ordered=True)
    table = table.sort_values(["method", "reference"])
    table.to_csv(args.imagenet_dir / "imagenet_selected_gamma_summary.csv", index=False)
    (args.imagenet_dir / "results_latex_table.tex").write_text(latex_table(table, selected_gamma))

    old = legacy[legacy["method"].isin(METHODS)].set_index(["method", "reference"])
    new_g5 = grid[grid["gamma"] == 5].set_index(["method", "reference"])
    comparisons = []
    for key in sorted(set(old.index) & set(new_g5.index)):
        comparisons.append((key[0], key[1], float(old.loc[key, "NMI"]), float(new_g5.loc[key, "NMI"])))
    max_delta = max((abs(new - previous) for _, _, previous, new in comparisons), default=float("nan"))
    winners = table.loc[table.groupby("reference", observed=True)["NMI"].idxmax(), ["reference", "method", "NMI"]]
    report = [
        "# ImageNet gamma and L2H-TURTLE report",
        "",
        f"- Selection rule: one gamma per dataset, maximizing held-out flat cache leaf accuracy.",
        f"- Selected gamma: `{selected_gamma:g}`.",
        f"- L2H-TURTLE: seed 0; class-aligned via train-set Hungarian bijection before L2H.",
        f"- Maximum gamma=5 NMI difference from the legacy pipeline among recomputed cache methods: `{max_delta:.6f}`.",
        "- Column winners:",
    ]
    report += [f"  - {DISPLAY[str(row.reference)]}: {row.method} ({row.NMI:.3f})" for row in winners.itertuples()]
    (args.imagenet_dir / "final_report.md").write_text("\n".join(report) + "\n")
    protocol = [
        "# Protocol note",
        "",
        "- Frozen features: separate DINOv2 and CLIP-ViT/L14 sample-memory cache responses, row-normalized then averaged.",
        "- Grid: 1, 2, 3, 5, 7, 10, 15, 20.",
        "- Selection: held-out flat ImageNet-1K cache leaf accuracy; semantic references are evaluation-only.",
        "- Cache-L2H(P), Cache-L2H(logP), Raw, Log-Lift, Confusion-Cache, and DCH are recomputed per gamma.",
        "- Centroid Linkage and Confusion-Centroid are gamma-independent and are carried over unchanged.",
        "- The task listed Confusion-Centroid as gamma-dependent, but its centroid prediction/confusion definition contains no cache sharpness.",
        "- L2H-TURTLE uses seed 0 because five seeds are substantially more expensive.",
    ]
    (args.imagenet_dir / "protocol_note.md").write_text("\n".join(protocol) + "\n")


def write_inat(args: argparse.Namespace) -> None:
    data = pd.read_csv(args.inat_dir / "gamma_grid_hard_source.csv")
    flat = {
        regime: pd.read_csv(args.inat_dir / "cache_grid" / regime / "flat_cache_accuracy.csv")
        for regime in data["regime"].unique()
    }
    selected = {
        regime: float(df.sort_values(["flat_cache_leaf_acc", "gamma"], ascending=[False, True]).iloc[0]["gamma"])
        for regime, df in flat.items()
    }
    lines = ["# iNaturalist21 gamma audit", "", "## Answers", ""]
    mpf = data[data["regime"] == "mpf300"]
    for level in ("order", "class", "phylum", "kingdom"):
        part = mpf[mpf["taxonomy_level"] == level]
        g5 = float(part[part["gamma"] == 5]["NMI"].iloc[0])
        best = part.loc[part["NMI"].idxmax()]
        lines.append(f"- mpf300 {level}: gamma=5 `{g5:.3f}`; best diagnostic gamma={best.gamma:g} `{best.NMI:.3f}`.")
    lines += [
        "- Per-regime semantic best gamma is diagnostic only and must not replace the long-tail audit.",
        "- The predeclared flat-cache selection chooses the sharpest tested gamma in every completed regime; this improves flat classification but can mask source-starvation collapse at some taxonomy levels.",
    ]
    for regime in ("random315k", "full"):
        if regime not in set(data["regime"]):
            continue
        part = data[data["regime"] == regime]
        lines.append(
            f"- {regime}: zero source rows remain `{part.zero_source_rows_pct.iloc[0]:.2f}%`; "
            f"minimum/maximum NMI over all gamma/levels are `{part.NMI.min():.3f}`/`{part.NMI.max():.3f}`."
        )
    lines += [
        "- Recommendation: keep gamma=5 for the main iNat long-tail audit and add the fixed-grid robustness table to the appendix.",
        "- Do not update the mpf300 Table-8 DCH row from per-level best-over-gamma values. A single flat-selected gamma may be reported separately.",
    ]
    (args.inat_dir / "gamma_audit_report.md").write_text("\n".join(lines) + "\n")
    (args.inat_dir / "recommendation_for_paper.md").write_text(
        "# Recommendation for paper\n\n"
        "Keep gamma=5 in the main iNaturalist21 long-tail audit. Report the fixed gamma grid in the appendix, "
        "because taxonomy-reference-wise selection would hide the source-row starvation failure mode. "
        "Do not replace Table-8-style DCH values with per-level best-over-gamma diagnostics.\n"
    )


def write_cifar(args: argparse.Namespace) -> None:
    best = pd.read_csv(args.cifar_best)
    note = [
        "# CIFAR gamma provenance",
        "",
        "- Table 1 DCH coarse values `0.805/0.631` match the legacy gamma=5 held-out result.",
        "- Table 2 DCH coarse values `0.814/0.652/0.713` match gamma=3.",
        "- Table 2 DCH fine values `0.923/0.852/0.921` match gamma=21.",
        "- Therefore Table 2 uses endpoint-specific best gamma rather than one gamma selected per dataset. This should be disclosed or replaced by a single predeclared selection rule.",
        "",
        "Recovered best-gamma records:",
        "",
        best.to_markdown(index=False),
    ]
    (args.inat_dir / "cifar_gamma_note.md").write_text("\n".join(note) + "\n")


def main() -> None:
    args = parse_args()
    write_imagenet(args)
    write_inat(args)
    write_cifar(args)


if __name__ == "__main__":
    main()
