"""Frozen single-run confirmatory evaluation script (tag: v3-frozen-prereg).

NEVER sweeps kappa or linkage. Runs frozen DCH v3 (Dgap, kappa=4.0, UPGMA, QI-micro,
row-L2, Empty(sum)>5% switch) ONCE per benchmark against all 10 A2-fixed centroid
baselines and frozen-P ablations, with joint class-level bootstrap + Holm-Bonferroni.
"""
from __future__ import annotations
import sys, os, json, time, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from dch_v3 import (
    FROZEN_CONFIG, run_dch_v3, all_centroid_trees, ablation_trees,
    eval_refs, joint_class_bootstrap, holm_bonferroni,
)


def git_info():
    try:
        sha = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"]).decode().strip()
        tag = subprocess.check_output(["git", "-C", ROOT, "describe", "--tags", "--always"]).decode().strip()
        dirty = bool(subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"]).decode().strip())
        return dict(commit=sha, tag=tag, dirty=dirty)
    except Exception as e:
        return dict(error=str(e))


def evaluate_benchmark(
    name: str,
    Xs: list[np.ndarray],
    y: np.ndarray,
    K: int,
    refs: dict,
    primary_keys: list[str],
    out_json: str,
    device: str = "cuda:0",
    extra_sensitivity_refs: dict | None = None,
):
    """Run frozen DCH v3 ONCE + all 10 centroids + ablations + joint bootstrap."""
    t0 = time.time()
    print(f"\n================ CONFIRMATION RUN: {name} ================", flush=True)
    print(f"N={len(y)}, K={K}, backbones={[X.shape for X in Xs]}, primary_keys={primary_keys}", flush=True)

    # 1. All 10 A2-fixed centroid baselines
    t_c = time.time()
    cent_trees, cent_reps = all_centroid_trees(Xs, y, K)
    print(f"Centroids built in {time.time() - t_c:.1f}s", flush=True)

    # 2. Frozen DCH v3 (SINGLE RUN, kappa=4.0)
    t_d = time.time()
    L_dch, P_used, dch_info = run_dch_v3(
        Xs, Xs, y, K,
        kappa=FROZEN_CONFIG["kappa"],
        loo=True,
        switch_thresh=FROZEN_CONFIG["switch_threshold"],
        device=device,
        centroids_bb_plain=cent_reps["bb_plain"],
    )
    print(
        f"DCH v3 built in {time.time() - t_d:.1f}s | deltas={[round(d, 5) for d in dch_info["deltas"]]} "
        f"| gammas={[round(g, 2) for g in dch_info["gammas"]]} "
        f"| empty_sum={dch_info["empty_sum_rate"]:.4f} | kernel={dch_info["kernel_used"]} "
        f"| A={dch_info["tree"]["A"]}/{K} | ipf_conv={dch_info["ipf"].get("converged")}",
        flush=True,
    )

    # 3. Frozen-P ablations + WardRh control
    abl_trees, abl_infos = ablation_trees(P_used, K, centroids_bb_plain=cent_reps["bb_plain"])

    # 4. Point scores on primary refs
    scores = {"DCH_v3": eval_refs(L_dch, refs, primary_keys)}
    for m, L in cent_trees.items():
        scores[m] = eval_refs(L, refs, primary_keys)
    for m, L in abl_trees.items():
        scores[m] = eval_refs(L, refs, primary_keys)

    # Identify strongest centroid baseline on primary endpoint
    cent_names = list(cent_trees.keys())
    best_cent = max(cent_names, key=lambda m: scores[m]["primary"])
    print(f"\nPrimary scores ({primary_keys}):", flush=True)
    print(f"  DCH_v3           : {scores["DCH_v3"]["primary"]:.4f}  { {k: round(v, 4) for k, v in scores["DCH_v3"]["per_ref"].items()} }", flush=True)
    for m in sorted(cent_names, key=lambda x: -scores[x]["primary"]):
        mark = " <-- BEST CENTROID" if m == best_cent else ""
        print(f"  {m:16s} : {scores[m]["primary"]:.4f}  { {k: round(v, 4) for k, v in scores[m]["per_ref"].items()} }{mark}", flush=True)
    print("  --- Frozen-P ablations & control ---", flush=True)
    for m in abl_trees:
        print(f"  {m:16s} : {scores[m]["primary"]:.4f}  { {k: round(v, 4) for k, v in scores[m]["per_ref"].items()} }", flush=True)

    # 5. Joint class-level bootstrap (B=1000, seed=0) vs all 10 centroids + key ablations
    t_b = time.time()
    B = FROZEN_CONFIG["bootstrap_B"]
    seed = FROZEN_CONFIG["bootstrap_seed"]
    boot_cent = {}
    for m in cent_names:
        boot_cent[m] = joint_class_bootstrap(L_dch, cent_trees[m], refs, K, primary_keys, B=B, seed=seed)
    holm_cent = holm_bonferroni({m: boot_cent[m]["p_raw"] for m in cent_names})
    for m in cent_names:
        boot_cent[m]["p_holm_10cent"] = holm_cent[m]

    boot_abl = {}
    for m in ("Global_Prior", "Masked_Prior", "Raw", "Unscaled", "QI_macro", "Log_Lift", "Control_WardRh"):
        boot_abl[m] = joint_class_bootstrap(L_dch, abl_trees[m], refs, K, primary_keys, B=B, seed=seed)

    # Per-ref joint bootstrap vs strongest centroid & Global_Prior
    boot_per_ref = {}
    for rk in refs:
        boot_per_ref[rk] = {
            f"vs_{best_cent}": joint_class_bootstrap(L_dch, cent_trees[best_cent], refs, K, [rk], B=B, seed=seed),
            "vs_Global_Prior": joint_class_bootstrap(L_dch, abl_trees["Global_Prior"], refs, K, [rk], B=B, seed=seed),
        }

    # Optional pre-registered sensitivity refs (e.g., DomainNet duplicate handling / excl. Others)
    sensitivity = {}
    if extra_sensitivity_refs:
        for sname, sref in extra_sensitivity_refs.items():
            s_scores = {"DCH_v3": eval_refs(L_dch, sref)["primary"]}
            for m in cent_names:
                s_scores[m] = eval_refs(cent_trees[m], sref)["primary"]
            for m in ("Global_Prior", "Raw", "Control_WardRh"):
                s_scores[m] = eval_refs(abl_trees[m], sref)["primary"]
            s_best = max(cent_names, key=lambda m: s_scores[m])
            s_boot = joint_class_bootstrap(L_dch, cent_trees[s_best], sref, K, list(sref.keys()), B=B, seed=seed)
            sensitivity[sname] = dict(scores=s_scores, best_centroid=s_best, boot_vs_best=s_boot)

    print(f"\nJoint bootstrap (B={B}) finished in {time.time() - t_b:.1f}s:", flush=True)
    bc = boot_cent[best_cent]
    print(
        f"  DCH_v3 vs {best_cent}: diff={bc["diff"]:+.4f}, bias={bc["bias"]:+.4f}, "
        f"BCa=[{bc["ci_bca"][0]:+.4f}, {bc["ci_bca"][1]:+.4f}], "
        f"basic=[{bc["ci_basic"][0]:+.4f}, {bc["ci_basic"][1]:+.4f}], "
        f"p_raw={bc["p_raw"]:.4f}, p_holm10={bc["p_holm_10cent"]:.4f}",
        flush=True,
    )
    gp = boot_abl["Global_Prior"]
    print(
        f"  DCH_v3 vs Global_Prior: diff={gp["diff"]:+.4f}, "
        f"BCa=[{gp["ci_bca"][0]:+.4f}, {gp["ci_bca"][1]:+.4f}], p_raw={gp["p_raw"]:.4f}",
        flush=True,
    )

    # Convert numpy types cleanly for JSON
    dch_info_clean = dict(dch_info)
    dch_info_clean["tree"] = {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in dch_info["tree"].items()
    }
    res = dict(
        benchmark=name,
        git=git_info(),
        frozen_config=FROZEN_CONFIG,
        N=int(len(y)),
        K=int(K),
        primary_keys=list(primary_keys),
        dch_info=dch_info_clean,
        best_centroid=best_cent,
        scores=scores,
        bootstrap_vs_centroids=boot_cent,
        bootstrap_vs_ablations=boot_abl,
        bootstrap_per_ref=boot_per_ref,
        sensitivity=sensitivity,
        seconds=round(time.time() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved confirmation report -> {out_json} ({res["seconds"]}s)", flush=True)
    return res
