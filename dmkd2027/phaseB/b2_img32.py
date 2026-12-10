"""WOS (bge, e5, fused) and CIFAR/CUB with SigLIP / ConvNeXtV2. CPU, reuses the Phase A2 helpers. Frozen DCH 2.0. Rules: RULES_04b.md."""
import sys, os, json, time, numpy as np; sys.dont_write_bytecode = True
O = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2"); sys.path.append(os.environ["DCH_PCFH"] + "/src")
import small_main as S; from dch2.frozen import *; from dch2.core import nmi, stable_probs; from scipy.sparse import csr_matrix; from multiprocessing import Pool
W = O + "/work_b2_fp32"; os.makedirs(W, exist_ok=True); DD = os.environ["DCH_DATA"]; EPS = 1e-12
IMG = {"cifar": dict(K=100, Kc=20, reps={"siglip": ["siglip"], "cnx_ft": ["cnx_ft"], "cnx_fcmae": ["cnx_fcmae"], "siglip+cnx_ft": ["siglip", "cnx_ft"], "siglip+cnx_fcmae": ["siglip", "cnx_fcmae"]}, G=(5, 21)),
       "cub": dict(K=200, Kc=37, reps={"siglip": ["siglip"], "cnx_ft": ["cnx_ft"], "cnx_fcmae": ["cnx_fcmae"], "siglip+cnx_ft": ["siglip", "cnx_ft"], "siglip+cnx_fcmae": ["siglip", "cnx_fcmae"]}, G=(5, 75))}
WOS = dict(K=134, Kc=7, reps={"bge": ["bge"], "e5": ["e5"], "fused": ["bge", "e5"]}, G=(1, 2, 5, 10, 20, 50, 100))
CF = {**IMG, "wos": WOS}
def load(ds, comp, part):
    if ds == "wos":
        z = np.load(O + "/wos/split.npz"); X = np.load(f"{O}/wos/{comp}.npy", mmap_mode="r"); return np.asarray(X[z["train" if part == "train" else "val"]], np.float32)
    sh = {"cifar": {"siglip": (4, 1), "cnx_ft": (2, 1), "cnx_fcmae": (2, 1)}, "cub": {"siglip": (1, 1), "cnx_ft": (1, 1), "cnx_fcmae": (1, 1)}}[ds][comp]; R = sh[0] if part == "train" else sh[1]; sp = "train" if part == "train" else "test"; return np.concatenate([np.load(f"{O}/imgfeat32/{comp}_{ds}_{sp}_{r}of{R}.npy") for r in range(R)]).astype(np.float32)
def labels(ds):
    if ds == "wos": z = np.load(O + "/wos/split.npz"); y = z["y"]; return y[z["train"]].astype(int), y[z["val"]].astype(int), z["parent"].astype(int)
    f = "cifar100" if ds == "cifar" else "cub"; return np.load(f"{DD}/labels/{f}_train.npy").astype(int), np.load(f"{DD}/labels/{f}_val.npy").astype(int), np.load(f"{os.environ['DCH_WORK']}/smoke_02b/work/{'cifar' if ds == 'cifar' else 'cub'}_par.npy")
def cache(a):
    ds, comp, g, what = a; K = CF[ds]["K"]; y, yv, _ = labels(ds); tag = f"{W}/{ds}_{comp}_g{g}"; t = time.time()
    if os.path.exists(f"{tag}_{what}.npy"): return
    X = load(ds, comp, "train")
    if what == "oof":
        out = np.zeros((len(y), K), np.float32)
        for hold in S.__dict__.get("folds", None) or __import__("pcfh_split").folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); out[hold] = stable_probs(X[hold], X[fit], y[fit], g, K)
        np.save(tag + "_oof.npy", out)
    else:
        np.save(tag + "_tr.npy", stable_probs(X, X, y, g, K, loo=True)); np.save(tag + "_va.npy", stable_probs(load(ds, comp, "val"), X, y, g, K)); np.save(tag + "_tr_done.npy", np.zeros(1))
    print("cache", tag, what, f"{time.time() - t:.0f}s", flush=True)
def norm(p): p = p.astype(np.float64); return p / p.sum(1, keepdims=True)
def P(ds, rep, g, what):
    q = [norm(np.load(f"{W}/{ds}_{c}_g{g}_{what}.npy")) for c in CF[ds]["reps"][rep]]; return q[0] if len(q) == 1 else fuse(*q)
def feat(ds, rep, part):
    l = [load(ds, c, part) for c in CF[ds]["reps"][rep]]; return l[0] if len(l) == 1 else np.concatenate([x / np.linalg.norm(x, axis=1, keepdims=True) for x in l], 1)
def trees(ds, rep, g):
    c = CF[ds]; K, Kc = c["K"], c["Kc"]; y, yv, par = labels(ds); p = P(ds, rep, g, "tr"); v = P(ds, rep, g, "va"); Q, n, pi, h, q = S.suff(p, K); act = n > 0; leaf = v.argmax(1); Qm = q_from(Q, n); T = {}
    for nm, (nl, no) in dict(DCH2=("QI-micro", "row-L2"), QImacro_rowL2=("QI-macro", "row-L2"), QImicro_rowmax=("QI-micro", "row-max")).items(): T[nm] = dch2_labels(Q, n, pi, nl, no)[0]
    T["DCH2_plain"] = tree_labels(normalise(residual(Q, n, pi, "QI-micro")[0], "row-L2")); T["Raw"] = tree_labels(Qm); T["LogLift"] = tree_labels(np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pi[None] + EPS)), 0))); Xt = feat(ds, rep, "train"); T["CentroidLinkage"] = S.sim_labels(S.cen_sim(Xt, y, K)); C = S.conf(y, h, K); T["ConfSim_avg"] = S.conf_labels(C, "average"); T["ConfSim_complete"] = S.conf_labels(C, "complete"); o = P(ds, rep, g, "oof").argmax(1); T["ConfCache_OOF"] = S.conf_labels(S.conf(y, o, K)); cp = np.empty(len(y), int)
    from pcfh_split import folds
    for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); cp[hold] = S.centroid_pred(Xt[fit], y[fit], Xt[hold], K)
    T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, cp, K)); T["CacheL2H_P"] = S.cache_l2h(p, False); T["CacheL2H_logP"] = S.cache_l2h(p, True); Nc = np.bincount(y, minlength=K); mac = float(np.mean([(h[y == k] == k).mean() for k in range(K) if Nc[k]])); cv = np.bincount(yv, minlength=K)
    inf = dict(loo_micro=float((h == y).mean()), loo_macro=mac, val_micro=float((leaf == yv).mean()), val_macro=float(np.mean([(leaf[yv == k] == k).mean() for k in range(K) if cv[k]])), empty_pct=float(100 * (~act).mean()), entropy=float(-(p * np.log(np.maximum(p, 1e-300))).sum(1).mean() / np.log(K)))
    return T, dict(p=p, q=q, h=h, o=o, y=y, yv=yv, par=par, leaf=leaf, act=act, n=n, inf=inf, K=K, Kc=Kc)
def run(a):
    ds, rep, g = a; t = time.time()
    try: T, c = trees(ds, rep, g)
    except FloatingPointError as e: print(ds, rep, g, "UNDEFINED", e, flush=True); return dict(ds=ds, rep=rep, g=g, undefined=str(e))
    out = dict(ds=ds, rep=rep, g=g, A=int(c["act"].sum()), K=c["K"], rows={m: S.score(L, c["act"], c["par"], c["Kc"], c["leaf"], c["yv"], c["K"]) for m, L in T.items()}, **c["inf"]); print(ds, rep, g, "A", out["A"], "LOO", round(out["loo_macro"], 4), "val", round(out["val_micro"], 4), {m: (round(v["cls_nmi"], 3), round(v["smp_nmi"], 3), round(v["dpA"], 3)) for m, v in out["rows"].items() if m in ("DCH2", "Raw", "CentroidLinkage", "ConfSim_avg", "ConfCache_OOF")}, f"{time.time() - t:.0f}s", flush=True); return out
def boot(a):
    ds, rep, g, rng = a; T, c = trees(ds, rep, g); K, Kc, p, q, h, o, y, yv, par, leaf = (c[k] for k in ("K", "Kc", "p", "q", "h", "o", "y", "yv", "par", "leaf")); N = len(p); res = []; fixed = {m: T[m] for m in ("CentroidLinkage", "ConfCentroid_OOF")}
    for s in rng:
        w = np.random.default_rng([7, s]).multinomial(N, np.full(N, 1 / N)).astype(float); nz = w > 0; M = csr_matrix((w[nz], (h[nz], np.flatnonzero(nz))), shape=(K, N)); Qb = np.asarray(M @ q); nb = np.bincount(h, weights=w, minlength=K); pb = (p * w[:, None]).sum(0) / N; act = nb > 0; mv = lambda L: (float(nmi(par, labels_at(L, Kc)[0])), float(nmi(par[yv], labels_at(L, Kc)[0][leaf])), float(dp_on_A(L, act, par))); Qm = q_from(Qb, nb); row = {"DCH2": mv(dch2_labels(Qb, nb, pb)[0]), "Raw": mv(tree_labels(Qm)), "LogLift": mv(tree_labels(np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pb[None] + EPS)), 0)))), "ConfSim_avg": mv(S.conf_labels(np.bincount(y * K + h, weights=w, minlength=K * K).reshape(K, K))), "ConfCache_OOF": mv(S.conf_labels(np.bincount(y * K + o, weights=w, minlength=K * K).reshape(K, K)))}
        row.update({m: mv(L) for m, L in fixed.items()}); res.append(row)
    return ds, rep, g, res
def cone(a):
    ds, comp = a; X = load(ds, comp, "train").astype(np.float64); y = labels(ds)[0]; X /= np.linalg.norm(X, axis=1, keepdims=True); i = np.sort(np.random.default_rng(0).choice(len(y), min(6000, len(y)), replace=False)); s = X[i] @ X[i].T; off = ~np.eye(len(i), dtype=bool); sm = (y[i][:, None] == y[i][None]) & off; df = y[i][:, None] != y[i][None]; nn = np.where(off, s, -9).max(1); return dict(ds=ds, rep=comp, intra=[float(s[sm].mean()), float(s[sm].std())], inter=[float(s[df].mean()), float(s[df].std())], sigma_s=float(s[off].std()), min=float(s[off].min()), nn_median=float(np.median(nn)))
if __name__ == "__main__":
    which = sys.argv[1]
    DS = ["wos"] if which == "wos" else ["cifar", "cub"]
    cj = [(d, c, g, w) for d in DS for c in sorted({x for l in CF[d]["reps"].values() for x in l}) for g in CF[d]["G"] for w in ("loo", "oof")]
    with Pool(8) as p: p.map(cache, cj, chunksize=1)
    with Pool(6) as p: R = p.map(run, [(d, r, g) for d in DS for r in CF[d]["reps"] for g in CF[d]["G"]], chunksize=1)
    with Pool(4) as p: C = p.map(cone, [(d, c) for d in DS for c in sorted({x for l in CF[d]["reps"].values() for x in l})])
    json.dump(dict(points=R, cone=C), open(f"{O}/b2_{which}32.json", "w"), indent=1); print("B2_POINTS", len(R))
    bj = []
    for d in DS:
        for r in CF[d]["reps"]:
            ok = [x for x in R if x["ds"] == d and x["rep"] == r and "rows" in x]; gs = {5} & {x["g"] for x in ok}; gs.add(max(ok, key=lambda x: x["loo_macro"])["g"]); bj += [(d, r, g, range(i, min(i + 50, 1000))) for g in sorted(gs) for i in range(0, 1000, 50)]
    with Pool(16) as p: B = p.map(boot, bj, chunksize=1)
    out = {}
    for d, r, g, res in B: out.setdefault(f"{d}|{r}|{g}", []).extend(res)
    json.dump(out, open(f"{O}/b2_{which}32_boot.json", "w")); print("B2_BOOT", {k: len(v) for k, v in out.items()})
