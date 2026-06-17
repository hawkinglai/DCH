#!/usr/bin/env python3
"""Build the verified ImageNet gamma=20 table and iNat mpf300 ddof audit."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/p2109416/STP-project")
OUT = ROOT / "PCFH_torch/outputs/v41_gamma20_inat_ddof1"
OUT.mkdir(parents=True, exist_ok=True)

METHODS = [
    "Cache-L2H(P)", "Cache-L2H(logP)", "Raw", "Log-Lift",
    "Centroid Linkage", "Confusion-Cache", "Confusion-Centroid",
    "L2H-TURTLE", "DCH",
]
REFS = ["artifact_organism", "entity13", "entity30", "living17", "nonliving26", "bird_subtree"]
CONSTANTS = ["Centroid Linkage", "Confusion-Centroid", "L2H-TURTLE"]


def image_table() -> None:
    selected = pd.read_csv(ROOT / "PCFH_torch/outputs/v37_gamma_protocol_cleanup/imagenet_reconciled_selected_gamma_table.csv")
    gamma5 = pd.read_csv("/home/p2109416/torch_PCFH/outputs/cx_experiments/cx_h_imagenet_table8/imagenet_table8_full.csv")
    cache_methods = [m for m in METHODS if m not in CONSTANTS]
    selected = selected[selected["method"].isin(cache_methods)][["method", "reference", "target_K", "NMI", "ARI", "ACC", "LP"]]
    constants = gamma5[gamma5["method"].isin(CONSTANTS)][["method", "reference", "target_K", "NMI", "ARI", "ACC", "LP"]]
    table = pd.concat([selected, constants], ignore_index=True)
    table["method"] = pd.Categorical(table["method"], METHODS, ordered=True)
    table["reference"] = pd.Categorical(table["reference"], REFS, ordered=True)
    table = table.sort_values(["method", "reference"]).reset_index(drop=True)
    assert len(table) == 54
    assert not table[["NMI", "ARI", "ACC"]].isna().any().any()
    table["method"] = table["method"].astype(str)
    table["reference"] = table["reference"].astype(str)
    table.to_csv(OUT / "imagenet_table8_gamma20_full.csv", index=False)

    check = constants.merge(
        gamma5[gamma5["method"].isin(CONSTANTS)][["method", "reference", "target_K", "NMI", "ARI", "ACC", "LP"]],
        on=["method", "reference", "target_K"],
        suffixes=("_gamma20_carried", "_gamma5"),
    )
    for metric in ["NMI", "ARI", "ACC", "LP"]:
        left, right = check[f"{metric}_gamma20_carried"], check[f"{metric}_gamma5"]
        check[f"{metric}_identical"] = left.eq(right) | (left.isna() & right.isna())
    check["all_metrics_identical"] = check[[f"{m}_identical" for m in ["NMI", "ARI", "ACC", "LP"]]].all(axis=1)
    check.to_csv(OUT / "imagenet_gamma_independent_consistency.csv", index=False)
    assert check["all_metrics_identical"].all()

    d20 = table[table["method"].eq("DCH")][["reference", "NMI"]].rename(columns={"NMI": "DCH_NMI_gamma20"})
    d5 = gamma5[gamma5["method"].eq("DCH")][["reference", "NMI"]].rename(columns={"NMI": "DCH_NMI_gamma5"})
    delta = d20.merge(d5, on="reference")
    delta["delta_gamma20_minus_gamma5"] = delta["DCH_NMI_gamma20"] - delta["DCH_NMI_gamma5"]
    delta["direction"] = np.where(delta["delta_gamma20_minus_gamma5"] > 0, "higher", np.where(delta["delta_gamma20_minus_gamma5"] < 0, "lower", "unchanged"))
    delta["reference"] = pd.Categorical(delta["reference"], REFS, ordered=True)
    delta.sort_values("reference").to_csv(OUT / "imagenet_dch_gamma20_vs_gamma5_nmi.csv", index=False)


def inat_tables() -> None:
    v34 = pd.read_csv(ROOT / "PCFH/outputs/v34_l2h_inat21_mpf300/results.csv")
    v34 = v34[v34["method"].isin(["L2H-TURTLE", "TURTLE level-specific"]) & v34["taxonomy_level"].isin(["order", "class", "phylum", "kingdom"])]
    dch = pd.read_csv(ROOT / "PCFH/outputs/v36_table3_dch_target_concentration/table3_dch_5seed.csv")
    dch = dch.rename(columns={"level": "taxonomy_level"})
    dch["method"] = "DCH Cut"
    wide = pd.concat([
        dch[["method", "taxonomy_level", "seed", "NMI", "ARI", "ACC", "LP"]],
        v34[["method", "taxonomy_level", "seed", "NMI", "ARI", "ACC", "LP"]],
    ], ignore_index=True)
    assert len(wide) == 60
    assert (wide.groupby(["method", "taxonomy_level"]).size() == 5).all()
    raw = wide.melt(
        id_vars=["method", "taxonomy_level", "seed"],
        value_vars=["NMI", "ARI", "ACC", "LP"],
        var_name="metric",
        value_name="value",
    ).sort_values(["method", "taxonomy_level", "metric", "seed"])
    raw.to_csv(OUT / "inat_mpf300_5seed_raw_long.csv", index=False)

    rows = []
    for (method, level, metric), group in raw.groupby(["method", "taxonomy_level", "metric"], sort=False):
        values = group["value"].to_numpy()
        std0 = float(values.std(ddof=0))
        std1 = float(values.std(ddof=1))
        rows.append({
            "method": method,
            "taxonomy_level": level,
            "metric": metric,
            "n": len(values),
            "mean": float(values.mean()),
            "std_ddof0": std0,
            "std_ddof1": std1,
            "std_ratio_ddof1_over_ddof0": std1 / std0 if std0 > 0 else np.nan,
            "std_abs_increase": std1 - std0,
            "rounded_3dp_std_changed": round(std1, 3) != round(std0, 3),
            "mean_pm_std_ddof0": f"{values.mean():.6f} +/- {std0:.6f}",
            "mean_pm_std_ddof1": f"{values.mean():.6f} +/- {std1:.6f}",
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "inat_mpf300_ddof1_summary_vs_ddof0.csv", index=False)
    wide.to_csv(OUT / "inat_mpf300_5seed_wide.csv", index=False)
    wide[wide["taxonomy_level"].eq("kingdom")].sort_values(["method", "seed"]).to_csv(
        OUT / "inat_mpf300_kingdom_5seed_evidence.csv", index=False
    )


image_table()
inat_tables()
