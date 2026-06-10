#!/usr/bin/env python3
"""Write paper-facing protocol-cleanup decisions from completed v35-v37 audits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

LEVELS = ("order", "class", "phylum", "kingdom")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cleanup-dir", type=Path, required=True)
    parser.add_argument("--imagenet-dir", type=Path, required=True)
    parser.add_argument("--inat-dir", type=Path, required=True)
    return parser.parse_args()


def write_cifar(out: Path) -> None:
    out.write_text(
        """# CIFAR protocol decision

- Keep the current numerical values only with explicit disclosure; no fair single-gamma rerun was completed in this cleanup.
- Table 1 DCH coarse uses the legacy held-out `gamma=5` result.
- Table 2 DCH coarse uses endpoint-selected `gamma=3`.
- Table 2 DCH fine uses endpoint-selected `gamma=21`.
- Table 1 and Table 2 are not directly comparable as a single-gamma protocol.
- Required manuscript action: disclose endpoint-specific best-gamma selection in the Table 2 caption and identify Table 1 as `gamma=5`, or rerun Table 2 under one predeclared dataset-level selection rule.
"""
    )


def write_imagenet(cleanup: Path, imagenet: Path) -> bool:
    details = json.loads((cleanup / "imagenet_reconciliation_details.json").read_text())
    cache_ok = bool(details["cache_l2h_p_reconciled"])
    confusion_ok = bool(details["confusion_cache_reconciled"])
    both = cache_ok and confusion_ok
    selected_ready = (cleanup / "imagenet_reconciled_selected_gamma_table.csv").exists()
    decision = "selected-gamma" if selected_ready else ("selected-gamma candidate" if both else "conservative")
    (cleanup / "imagenet_table_decision.md").write_text(
        f"""# ImageNet table decision

- Decision: **{decision}**.
- Cache-L2H(P) gamma=5 legacy reproduction: **{'pass' if cache_ok else 'fail'}**.
- Confusion-Cache gamma=5 legacy reproduction: **{'pass' if confusion_ok else 'fail'}**.
- L2H-TURTLE seed-0 row may be added because it is gamma-independent.
- {'The selected-gamma table has been regenerated with legacy-faithful Cache-L2H(P) and train-OOF Confusion-Cache; it may replace the main ImageNet table.' if selected_ready else ('Before replacing the main table, regenerate the selected-gamma table with the reconciled Cache-L2H(P) and train-OOF Confusion-Cache protocols.' if both else 'Keep all legacy cache-derived rows in the main table and retain selected-gamma results as appendix diagnostics.')}
"""
    )
    return selected_ready


def robustness_rows(data: pd.DataFrame) -> pd.DataFrame:
    wanted = [
        ("mpf300", 5),
        ("mpf300", 20),
        ("random315k", 5),
        ("random315k", 20),
        ("full", 5),
        ("full", 20),
    ]
    rows = []
    for regime, gamma in wanted:
        part = data[(data["regime"] == regime) & (data["gamma"] == gamma)]
        row = {"Regime": regime, "Gamma": gamma}
        for level in LEVELS:
            row[f"{level.title()} NMI"] = float(part[part["taxonomy_level"] == level]["NMI"].iloc[0])
        row["Zero source rows (%)"] = float(part["zero_source_rows_pct"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def write_robustness(cleanup: Path, inat: Path) -> None:
    table = robustness_rows(pd.read_csv(inat / "gamma_grid_hard_source.csv"))
    table.to_csv(cleanup / "inat21_gamma_robustness_table.csv", index=False)
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Regime & $\gamma$ & Order & Class & Phylum & Kingdom & Zero rows (\%) \\",
        r"\midrule",
    ]
    for row in table.itertuples(index=False, name=None):
        regime, gamma, order, cls, phylum, kingdom, zero = row
        lines.append(f"{regime} & {gamma:g} & {order:.3f} & {cls:.3f} & {phylum:.3f} & {kingdom:.3f} & {zero:.2f} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (cleanup / "inat21_gamma_robustness_table.tex").write_text("\n".join(lines) + "\n")


def five_seed_decision(cleanup: Path) -> tuple[str, str]:
    path = cleanup / "mpf300_gamma20_table8_5seed.csv"
    if not path.exists():
        return "blocked", "The gamma=20 five-seed run is incomplete; keep the current gamma=5 DCH Cut row."
    data = pd.read_csv(path)
    means = data.groupby("level")[["NMI", "ARI", "ACC", "LP"]].mean()
    legacy = {
        "order": {"NMI": 0.700, "ARI": 0.424, "ACC": 0.460, "LP": 0.695},
        "class": {"NMI": 0.699, "ARI": 0.565, "ACC": 0.691, "LP": 0.841},
        "phylum": {"NMI": 0.696, "ARI": 0.720, "ACC": 0.825, "LP": 0.912},
        "kingdom": {"NMI": 0.346, "ARI": 0.247, "ACC": 0.688, "LP": 0.761},
    }
    improved = sum(float(means.loc[level, metric]) > legacy[level][metric] for level in LEVELS for metric in legacy[level])
    total = len(LEVELS) * 4
    if improved >= 13:
        return "update", f"gamma=20 improves {improved}/{total} reported level-metric means; update only the DCH Cut row."
    return "keep", f"gamma=20 improves {improved}/{total} reported level-metric means; the pattern is mixed, so keep gamma=5."


def write_inat(cleanup: Path, decision: str, reason: str) -> None:
    (cleanup / "inat21_gamma_decision.md").write_text(
        f"""# iNaturalist21 gamma decision

- Keep the main long-tail audit at `gamma=5` only as an explicitly labeled fixed historical operating point.
- Remove universal-collapse wording: gamma=15-20 recovers order/class in severe regimes, full gamma=20 recovers phylum, while kingdom and random315k phylum remain collapsed.
- Add the compact fixed-grid robustness table to the appendix.
- Table-8-style DCH row decision: **{decision}**. {reason}
"""
    )


def write_recommendations(cleanup: Path, imagenet_ready: bool, table8_decision: str, table8_reason: str) -> None:
    image_action = (
        "The reconciled selected-gamma table is complete and may replace the legacy main table."
        if imagenet_ready
        else "Use the conservative ImageNet update: retain legacy cache rows, add L2H-TURTLE, and keep gamma-selected results diagnostic."
    )
    text = f"""# Recommendation for manuscript

1. Disclose that CIFAR Table 2 uses endpoint-specific best gamma (`3` coarse, `21` fine), while Table 1 uses `gamma=5`; these tables are not a single-gamma comparison.
2. ImageNet: {image_action}
3. Label every main iNaturalist21 long-tail result as the fixed historical `gamma=5` operating point and replace universal-collapse claims with scale-dependent wording.
4. Add `inat21_gamma_robustness_table.tex` to the appendix.
5. Table-8-style DCH row: **{table8_decision}**. {table8_reason}
"""
    (cleanup / "recommendation_for_manuscript.md").write_text(text)
    (cleanup / "final_report.md").write_text(
        "# Unified gamma protocol cleanup\n\n"
        + text.split("\n", 2)[2]
        + "\nNo main-paper table was updated from seed-0 diagnostics or unreconciled refactor results.\n"
    )


def main() -> None:
    args = parse_args()
    args.cleanup_dir.mkdir(parents=True, exist_ok=True)
    write_cifar(args.cleanup_dir / "cifar_protocol_decision.md")
    imagenet_ready = write_imagenet(args.cleanup_dir, args.imagenet_dir)
    write_robustness(args.cleanup_dir, args.inat_dir)
    table8_decision, table8_reason = five_seed_decision(args.cleanup_dir)
    write_inat(args.cleanup_dir, table8_decision, table8_reason)
    write_recommendations(args.cleanup_dir, imagenet_ready, table8_decision, table8_reason)


if __name__ == "__main__":
    main()
