import sys, os, glob, json, numpy as np; sys.dont_write_bytecode = True
H = os.environ["DCH_WORK"] + "/phaseA2"; sys.path.insert(0, H); sys.path.append(os.environ["DCH_WORK"] + "/smoke_02b"); O = os.path.dirname(os.path.abspath(__file__)); W = O + "/work"; W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"
from dch2.frozen import *; from dch2.core import nmi; from multiprocessing import Pool
LV = {"order": 273, "class": 51, "phylum": 13}; SEEDS = (0, 1, 2, 3, 42)
def merge(ds, seed, gtag, R):
    fs = [f"{W}/{ds}_s{seed}_g{gtag}_r{r}of{R}.npz" for r in range(R)]; Z = [np.load(f) for f in fs]; out = {}
    for k in sorted({x[:-2] for x in Z[0].files if x.endswith("_Q")}):
        o = {m: sum(z[f"{k}_{m}"] for z in Z) for m in ("Q", "n", "pi", "hit")}; o["vp"] = np.concatenate([z[f"{k}_vp"] for z in Z]).astype(int); o["ent"] = float(sum(float(z[f"{k}_ent"]) for z in Z)); o["minres"] = float(min(float(z[f"{k}_minres"]) for z in Z)); o["zero"] = int(sum(int(z[f"{k}_zero"]) for z in Z)); out[k] = o
    return out
def lab(ds, seed):
    if ds == "imagenet": z = np.load(H + "/work/imnet_labels.npz"); return z["yt"], z["yv"], 1000
    yt, yv = np.load(W2 + "/inat_yt.npy"), np.load(W2 + "/inat_yv.npy"); return (yt if ds == "inatfull" else yt[np.load(f"{W2}/inat_idx_mpf300_{seed}.npy")]), yv, 1103
def point(a):
    ds, seed, k, o = a; y, yv, K = lab(ds, seed); Nc = np.bincount(y, minlength=K).astype(float); N = len(y); n = o["n"]; act = n > 0; okv = o["vp"] == yv; cv = np.bincount(yv, minlength=K); r = dict(ds=ds, seed=seed, key=k, A=int(act.sum()), K=K, empty_pct=float(100 * (~act).mean()), loo_micro=float(o["hit"].sum() / N), loo_macro=float(np.mean(o["hit"] / Nc)), val_micro=float(okv.mean()), val_macro=float(np.mean((np.bincount(yv[okv], minlength=K) / np.maximum(cv, 1))[cv > 0])), entropy=o["ent"] / N / np.log(K), min_residual=o["minres"], zero_residual_rows=o["zero"], rows={})
    T = {"DCH2": dch2_labels(o["Q"], n, o["pi"] / N)[0], "QImacro": dch2_labels(o["Q"], n, o["pi"] / N, "QI-macro", "row-L2")[0], "plain": tree_labels(normalise(residual(o["Q"], n, o["pi"] / N, "QI-micro")[0], "row-L2"))}
    if ds == "imagenet":
        import imeval as I
        for m, L in T.items(): e = I.evaluate(L, act, o["vp"], yv); r["rows"][m] = dict({x: dict(cls=e[x]["cls"], smp=e[x]["smp"], dpA=e[x]["dpA"]) for x in I.ORDER}, mean_cls=e["mean_cls"], mean_smp=e["mean_smp"], mean_dpA=float(np.mean([e[x]["dpA"] for x in I.ORDER])))
    else:
        for m, L in T.items():
            e = {}
            for l, kk in LV.items(): p = np.load(f"{W2}/inat_par_{l}.npy"); la, _ = labels_at(L, kk); e[l] = dict(cls=float(nmi(p, la)), smp=float(nmi(p[yv], la[o["vp"]])), dpA=float(dp_on_A(L, act, p)), K_eff=int(len(np.unique(la))))
            r["rows"][m] = e
    return r
if __name__ == "__main__":
    J = []
    for ds, seed, gt, R in [("imagenet", 0, "20-35-50-75", 8), ("inatfull", 0, "50-100-200", 8)] + [("mpf300", s, "50-100-200", 1) for s in SEEDS]:
        if not all(os.path.exists(f"{W}/{ds}_s{seed}_g{gt}_r{r}of{R}.npz") for r in range(R)): print("skip", ds, seed); continue
        M = merge(ds, seed, gt, R); J += [(ds, seed, k, o) for k, o in M.items()]
        if ds == "imagenet": z = np.load(H + "/work/imnet_g20.npz"); o = M["g20_fused"]; print("CHECK imagenet g20 fused vs Phase A2: n equal", np.array_equal(o["n"], z["n"]), "max|dn|", np.abs(o["n"] - z["n"]).max(), "Q/n max diff %.2e" % np.abs((o["Q"] / np.maximum(o["n"], 1)[:, None]) - (z["Q"] / np.maximum(z["n"], 1)[:, None])).max(), "val pred agree", (o["vp"] == z["val_pred"]).mean())
        if ds == "inatfull": z = np.load(W2 + "/inat_full_s0_g50.npz"); o = M["g50_fused"]; print("CHECK inat full g50 fused vs 02b: max|dn|", np.abs(o["n"] - z["P_n"]).max(), "val agree", (o["vp"] == z["val_P"]).mean())
    with Pool(24) as p: Rr = p.map(point, J, chunksize=1)
    json.dump(Rr, open(O + "/b1_results.json", "w"), indent=1)
    for r in Rr: print(r["ds"], r["seed"], r["key"], f"|A|/K {r['A']}/{r['K']} LOO {r['loo_micro']:.4f}/{r['loo_macro']:.4f} val {r['val_micro']:.4f}/{r['val_macro']:.4f} H {r['entropy']:.3f} minres {r['min_residual']:.1e} zero {r['zero_residual_rows']}", {m: ((round(e["mean_cls"], 3), round(e["mean_smp"], 3)) if r["ds"] == "imagenet" else [round(e[l]["smp"], 3) for l in LV]) for m, e in r["rows"].items()})
    print("B1_MERGED", len(Rr))
