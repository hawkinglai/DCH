"""Table 3 primary test with seeds averaged per pair (n = 10), Wilcoxon zsplit, Holm over the same four methods.
Reads F3/<ds>_raw.json written by f3_probe_inject.py; rank = matrix percentile (merge percentile for L2H), as there."""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ["DCH_WORK"] + "/frozen_v3")
from scipy.stats import wilcoxon
from dch_v3.eval_stats import holm_bonferroni
M = ("Mean-Prob", "Confusion-Sim", "L2H (softened)", "Centroid mean-centered UPGMA")
out = {}
for ds, f in (("imagenet", "F3/F3_imagenet_raw.json"), ("cifar", "F3/F3_cifar_raw.json")):
    d = json.load(open(f)); sr = sorted([r for r in d["runs"] if r["cond"] == "soft0.2"], key=lambda r: r["seed"])
    rk = lambda r, m: {tuple(p["pair"]): (p["mat_pct"] if p["mat_pct"] is not None else p["merge_pct"]) for p in r["methods"][m]["pairs"]}
    pairs = list(rk(sr[0], "DCH"))
    res = {}
    for m in M:
        D = np.array([[rk(r, "DCH")[p] - rk(r, m)[p] for p in pairs] for r in sr]).mean(0)
        res[m] = dict(median_diff=float(np.median(D)), n=len(D), p_raw=float(wilcoxon(D, zero_method="zsplit").pvalue))
    hb = holm_bonferroni({m: v["p_raw"] for m, v in res.items()})
    for m in res: res[m]["p_holm"] = hb[m]
    clean = [r["meta"]["val_top1"] for r in d["runs"] if r["cond"] == "clean"]
    out[ds] = dict(tests=res, clean_val_top1_mean=float(np.mean(clean)), clean_val_top1=clean)
json.dump(out, open("F3/F3_n10.json", "w"), indent=1)
for ds, v in out.items():
    print(ds, {m: (round(t["median_diff"], 5), round(t["p_holm"], 4)) for m, t in v["tests"].items()}, "clean top1", [round(x, 4) for x in v["clean_val_top1"]])
