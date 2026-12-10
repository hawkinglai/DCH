"""E3 + Part C2 on the seen datasets (amendment 2 §4) and the partitions E6 needs. CPU.
For every E1 point: external baselines (Centroid Linkage + E3 i-iii, E3 iv class-mean kernel affinity where per-query P exists, Confusion-Sim avg,
Confusion-Cache OOF where available, Confusion-Centroid OOF, L2H-TURTLE where it exists), DCH 2.0 (recomputed; must equal E1), and the permutation chance of the
DCH 2.0 cut per reference (1000 perms, rng 0). The 42 E1 variants are read from phaseC/e1_points.json.
Usage: seen_all.py prep  (gamma-free trees: centroids, centroid OOF, L2H; serial, heavy IO) | points | cachel2h"""
import sys, os, json, time; os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); sys.dont_write_bytecode = True
import numpy as np, pickle
H = os.path.dirname(os.path.abspath(__file__)); W = H + "/work/seen"; os.makedirs(W, exist_ok=True); sys.path.insert(0, H)
import eval_h2 as EH; e1 = EH.e1; S = EH.S
from dch2.frozen import labels_at, dch2_labels, q_from
from dch2.core import nmi, stable_probs, linkage, fcluster
from pcfh_split import folds
from multiprocessing import Pool
A2, PB, PC = EH.A2, EH.PB, EH.PC; D = os.environ["DCH_DATA"]; W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"
E6_SETTINGS = [("small", "cifar", "fused", 5), ("small", "cub", "fused", 5), ("wos", "fused", 5), ("imagenet", 5), ("inat", "inatfull", 0, 50)] + [("three", ds, k, g) for ds in ("shapenet55", "modelnet40") for k, g in (("sum", 2000), ("sum", 5000), ("mean", 50), ("mean", 200))]
E6_METHODS = ["DCH2", "CentroidLinkage", "Centroid_centred", "Centroid_ward", "Centroid_csls", "ConfSim_avg", "ConfCache_OOF", "ConfCentroid_OOF", "L2H_TURTLE", "Raw", "LogLift"]
def l2(x): return x / np.linalg.norm(x, axis=1, keepdims=True)
# ---------- centroid trees from class means (identical to eval_h2.centroid_trees; checked on CIFAR in prep) ----------
def trees_from_means(C, mu, K):
    """C: class means of the row-normalised features; mu: global mean of the row-normalised features."""
    T = {}; Cn = l2(C); T["CentroidLinkage"] = S.sim_labels(Cn @ Cn.T); Cc = l2(C - mu[None]); T["Centroid_centred"] = S.sim_labels(Cc @ Cc.T)
    Z = linkage(Cn, method="ward"); T["Centroid_ward"] = {k: fcluster(Z, k, "maxclust") - 1 for k in range(K, 1, -1)}
    Sm = Cn @ Cn.T; k = min(10, K - 1); r = np.sort(np.where(np.eye(K, dtype=bool), -9, Sm), 1)[:, -k:].mean(1); T["Centroid_csls"] = S.sim_labels(2 * Sm - r[:, None] - r[None]); return T
def stream_means(load_chunk, N, y, K, fold_list=None):
    """Class sums of row-normalised concatenated features, global mean; with folds also per-fold class sums (for centroid OOF)."""
    s = None; cnt = np.bincount(y, minlength=K).astype(float); fid = None
    if fold_list is not None: fid = np.empty(N, int); [fid.__setitem__(np.asarray(h), i) for i, h in enumerate(fold_list)]; fs = None
    for a in range(0, N, 65536):
        x = l2(load_chunk(a, min(a + 65536, N)).astype(np.float64)); yy = y[a:a + 65536]
        if s is None: s = np.zeros((K, x.shape[1])); tot = np.zeros(x.shape[1]); fs = np.zeros((5, K, x.shape[1])) if fid is not None else None
        np.add.at(s, yy, x); tot += x.sum(0)
        if fid is not None: np.add.at(fs, (fid[a:a + 65536], yy), x)
    return s / np.maximum(cnt[:, None], 1), tot / N, fs, fid, cnt
def centroid_oof(load_chunk, N, y, K, s_tot, fs, fid):
    pred = np.empty(N, int); cnt = np.bincount(y, minlength=K).astype(float); fc = np.stack([np.bincount(y[fid == f], minlength=K) for f in range(5)]).astype(float)
    Cf = [l2((s_tot - fs[f]) / np.maximum(cnt - fc[f], 1)[:, None]) for f in range(5)]
    for a in range(0, N, 65536):
        x = l2(load_chunk(a, min(a + 65536, N)).astype(np.float64)); ff = fid[a:a + 65536]
        for f in range(5):
            m = ff == f
            if m.any(): pred[a:a + 65536][m] = (x[m] @ Cf[f].T).argmax(1)
    return pred
# ---------- contexts ----------
def fixed_path(key): return f"{W}/fixed_{key}.pkl"
def small_ctx(ds, rep, g):
    K, Kc = S.CFG[ds][1:]; par = S.parents(ds)
    if rep == "fused": p = S.prob(ds, "fused", g, "tr"); y = S.lab(ds, "train"); o = S.prob(ds, "fused", g, "oof").argmax(1)
    else:
        sys.path.insert(0, PB); import b2_img32 as B; p = B.P(ds, rep, g, "tr"); y = B.labels(ds)[0]
        try: o = B.P(ds, rep, g, "oof").argmax(1)
        except FileNotFoundError: o = oof_cache([B.load(ds, c_, "train") for c_ in B.CF[ds]["reps"][rep]], y, g, K, f"{ds}_{rep}_g{g}")
    return dict(K=K, p=p, y=y, o=o, refs={"coarse": (np.arange(K), par, Kc)}, cut="full", fixed=f"{ds}_{rep}")
def wos_ctx(rep, g):
    sys.path.insert(0, PB); import b2_text_img as B; p = B.P("wos", rep, g, "tr"); y, _, par = B.labels("wos"); K = 134
    try: o = B.P("wos", rep, g, "oof").argmax(1)
    except FileNotFoundError: o = oof_cache([B.load("wos", c, "train") for c in B.CF["wos"]["reps"][rep]], y, g, K, f"wos_{rep}_g{g}")
    return dict(K=K, p=p, y=y, o=o, refs={"coarse": (np.arange(K), par, 7)}, cut="full", fixed=f"wos_{rep}")
def oof_cache(Xs, y, g, K, tag):
    f = f"{W}/oof_{tag}.npy"
    if not os.path.exists(f):
        ps = []
        for X in Xs:
            out = np.zeros((len(y), K))
            for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); out[hold] = stable_probs(X[hold], X[fit], y[fit], g, K)
            ps.append(out / out.sum(1, keepdims=True))
        np.save(f, (ps[0] if len(ps) == 1 else 0.5 * (ps[0] + ps[1])).argmax(1))
    return np.load(f)
def three_ctx(ds, kern, g):
    sys.path.insert(0, PB + "/eval3d"); import eval3d as E3; c = E3.ctx(ds, kern, g); sc = np.flatnonzero(c["par"] >= 0)
    return dict(K=c["K"], p=c["p"], y=c["y"], o=c["o"], cen_oof=c["c"], refs={"coarse": (sc, c["par"][sc], c["Kc"])}, cut="induced", fixed=f"three_{ds}")
def inat_ctx(reg, seed, g):
    LV = {"order": 273, "class": 51, "phylum": 13}; K = 1103; refs = {l: (np.arange(K), np.load(f"{W2}/inat_par_{l}.npy"), kk) for l, kk in LV.items()}; c = dict(K=K, refs=refs, cut="full", fixed=f"inat_{reg}_{seed}", p=None, o=None)
    yt = np.load(W2 + "/inat_yt.npy"); idx = None if reg == "inatfull" else np.load(f"{W2}/inat_idx_mpf300_{seed}.npy"); c["y"] = yt if idx is None else yt[idx]
    if reg == "mpf300" and g in (5, 50):
        sys.path.insert(0, A2); import inat_main as IM; q = IM.per_query(reg, seed, g, "sum"); c["h"] = q["h"]; c["Abar"] = inat_abar(reg, seed, g, c["y"], K)
    return c
def inat_abar(reg, seed, g, y, K):
    sys.path.insert(0, os.environ["DCH_WORK"] + "/smoke_02b"); import stats as st; a = np.load(st.inat_paths(reg, seed, g, "train", "dino"), mmap_mode="r"); b = np.load(st.inat_paths(reg, seed, g, "train", "clip"), mmap_mode="r"); M = np.zeros((K, K))
    for s in range(0, len(y), 16384): pa = np.asarray(a[s:s + 16384], np.float64); pb = np.asarray(b[s:s + 16384], np.float64); p = 0.5 * (pa / pa.sum(1, keepdims=True) + pb / pb.sum(1, keepdims=True)); np.add.at(M, y[s:s + 16384], p)
    return M / np.maximum(np.bincount(y, minlength=K)[:, None], 1)
def imagenet_ctx(g):
    sys.path.insert(0, A2); import imeval as I; K = 1000; z = np.load(A2 + "/work/imnet_labels.npz"); y = z["yt"]; c = dict(K=K, y=y, p=None, refs={r: (I.REFS[r][0], I.REFS[r][1], k) for r, k in I.KREF.items()}, cut="imagenet", fixed="imagenet")
    if g <= 20:
        zz = np.load(f"{A2}/work/imnet_g{g}.npz"); c["h"] = zz["hard"].astype(int); V35 = I.PT_ + "/outputs/arxiv_outputs/v35_imagenet_l2h_turtle_gamma/cache_grid/full"; a = np.load(f"{V35}/train_dino_g{g}.npy", mmap_mode="r"); b = np.load(f"{V35}/train_clip_g{g}.npy", mmap_mode="r"); M = np.zeros((K, K))
        for s in range(0, len(y), 16384): pa = np.asarray(a[s:s + 16384], np.float64); pb = np.asarray(b[s:s + 16384], np.float64); p = 0.5 * (pa / pa.sum(1, keepdims=True) + pb / pb.sum(1, keepdims=True)); p /= p.sum(1, keepdims=True); np.add.at(M, y[s:s + 16384], p)
        c["Abar"] = M / np.bincount(y, minlength=K)[:, None]
    if g == 5: c["o"] = np.load(A2 + "/work/imnet_oof_pred_g5.npy").astype(int)
    return c
def ctx(spec):
    kind, *a = spec
    return {"small": small_ctx, "wos": wos_ctx, "three": three_ctx, "inat": inat_ctx, "imagenet": imagenet_ctx}[kind](*a)
# ---------- partitions per reference ----------
def parts(L, c):
    out = {}
    if c["cut"] == "imagenet":
        sys.path.insert(0, A2); import imeval as I; sn = I.snaps_from(L)
        for r, (lv, tr, k) in c["refs"].items(): out[r] = (lv, tr, I.tin.snapshot_assignments(sn, lv, k) if r == "artifact_organism" else I.tin.exact_induced_assignments(sn, lv, k))
        return out
    for r, (lv, tr, k) in c["refs"].items():
        if c["cut"] == "full": out[r] = (lv, tr, labels_at(L, k)[0][lv])
        else: sys.path.insert(0, PB + "/eval3d"); import eval3d as E3; out[r] = (lv, tr, E3.induced(L, lv, k))
    return out
# ---------- gamma-free trees ----------
def prep_small(ds, rep):
    K = S.CFG[ds][1]
    if rep == "fused": X = S.concat(ds, "fused", "train"); y = S.lab(ds, "train")
    else: sys.path.insert(0, PB); import b2_img32 as B; X = B.feat(ds, rep, "train"); y = B.labels(ds)[0]
    return X, y, K
def prep(key):
    f = fixed_path(key)
    if os.path.exists(f): return
    t = time.time(); T = {}
    if key.startswith(("cifar", "cub", "wos")):
        ds, rep = key.split("_", 1)
        if ds == "wos": sys.path.insert(0, PB); import b2_text_img as B; X = B.feat("wos", rep, "train"); y = B.labels("wos")[0]; K = 134
        else: X, y, K = prep_small(ds, rep)
        T = EH.centroid_trees(X, y, K); cp = np.empty(len(y), int)
        for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); cp[hold] = S.centroid_pred(X[fit], y[fit], X[hold], K)
        T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, cp, K))
        if rep == "fused" and ds in ("cifar", "cub"):
            for sd in ((0, 1, 2, 3, 42) if ds == "cifar" else (0, 1, 2, 3, 4)): T[f"L2H_TURTLE_s{sd}"] = S.steps_labels(S.l2h_steps(S.l2h_turtle(ds, sd)), K)
            C, mu, _, _, _ = stream_means(lambda a, b: X[a:b], len(y), y, K); T2 = trees_from_means(C, mu, K); T["_check_means_equal"] = all(np.array_equal(T2[m][k], T[m][k]) for m in T2 for k in (2, 5, 20, K // 2))
    elif key.startswith("three"):
        ds = key.split("_", 1)[1]; sys.path.insert(0, PB + "/eval3d"); import eval3d as E3; X = np.load(f"{E3.F}/{ds}_train.npy").astype(np.float32); y = E3.lab(ds)[0]; K = int(y.max()) + 1; T = EH.centroid_trees(X, y, K); T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, E3.cen_oof(ds), K))
    elif key == "imagenet":
        sys.path.insert(0, A2); import imeval as I; z = np.load(A2 + "/work/imnet_labels.npz"); y = z["yt"]; K = 1000; Xs = [np.load(f"{D}/representations/{r}/imagenet_train.npy", mmap_mode="r") for r in ("dinov2", "clipvitL14")]
        lc = lambda a, b: np.concatenate([l2(np.asarray(X[a:b], np.float64)) for X in Xs], 1); fl = folds(y); C, mu, fs, fid, cnt = stream_means(lc, len(y), y, K, fl); T = trees_from_means(C, mu, K); cp = centroid_oof(lc, len(y), y, K, C * cnt[:, None], fs, fid); T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, cp, K)); T["L2H_TURTLE"] = I.z_tree(np.load(I.LINK + "l2h_turtle.npy")) if hasattr(I, "LINK") else I.z_tree(np.load(os.environ["DCH_WORK"] + "/artifacts/l2h_turtle.npy")); T["CentroidLinkage_paperfile"] = I.z_tree(np.load(os.environ["DCH_WORK"] + "/artifacts/centroid_linkage.npy")); T["_centroid_oof_acc"] = float((cp == y).mean())
    elif key.startswith("inat"):
        _, reg, seed = key.split("_"); seed = int(seed); K = 1103; yt = np.load(W2 + "/inat_yt.npy"); idx = None if reg == "inatfull" else np.load(f"{W2}/inat_idx_mpf300_{seed}.npy"); y = yt if idx is None else yt[idx]; Xs = [np.load(f"{D}/representations/{r}/inat21_train.npy", mmap_mode="r") for r in ("dinov2", "clipvitL14")]
        lc = (lambda a, b: np.concatenate([l2(np.asarray(X[a:b], np.float64)) for X in Xs], 1)) if idx is None else (lambda a, b: np.concatenate([l2(np.asarray(X[np.sort(idx[a:b])], np.float64))[np.argsort(np.argsort(idx[a:b]))] for X in Xs], 1))
        fl = folds(y); C, mu, fs, fid, cnt = stream_means(lc, len(y), y, K, fl); T = trees_from_means(C, mu, K); cp = centroid_oof(lc, len(y), y, K, C * cnt[:, None], fs, fid); T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, cp, K)); T["_centroid_oof_acc"] = float((cp == y).mean())
    pickle.dump(T, open(f, "wb")); print("prep", key, f"{time.time() - t:.0f}s", {k: v for k, v in T.items() if k.startswith("_")}, flush=True)
def fixed_keys():
    return [f"{d}_{r}" for d in ("cifar", "cub") for r in ("fused", "siglip", "cnx_ft", "siglip+cnx_ft")] + [f"wos_{r}" for r in ("bge", "e5", "fused")] + ["three_shapenet55", "three_modelnet40", "imagenet"] + [f"inat_mpf300_{s}" for s in (0, 1, 2, 3, 42)] + ["inat_inatfull_0"]
# ---------- points ----------
def point(spec):
    t = time.time(); spec = tuple(spec)
    try: c = ctx(spec); e = e1.make(spec)
    except Exception as ex: return dict(spec=list(spec), undefined=f"{type(ex).__name__}: {ex}")
    K = c["K"]; Q, n, pi = e["Q"], e["n"], e["pi"]; act = n > 0; T = {}
    try: T["DCH2"] = dch2_labels(Q, n, pi)[0] if act.sum() >= 2 else "FloatingPointError: |A|<2"
    except Exception as ex: T["DCH2"] = f"{type(ex).__name__}: {ex}"
    tt = e1.trees(Q, n, pi, ["none|debias-only|plain", "LogLift|debias-only|plain"]); T["Raw"] = tt["none|debias-only|plain"]; T["LogLift"] = tt["LogLift|debias-only|plain"]
    for m, L in pickle.load(open(fixed_path(c["fixed"]), "rb")).items():
        if not m.startswith("_"): T[m] = L
    y = c["y"]; h = c["h"] if "h" in c else (c["p"].argmax(1) if c.get("p") is not None else None)
    if h is not None: T["ConfSim_avg"] = S.conf_labels(S.conf(y, h, K), "average")
    else: T["ConfSim_avg"] = "n/a: no per-query argmax stored"
    T["ConfCache_OOF"] = S.conf_labels(S.conf(y, c["o"], K)) if c.get("o") is not None else "n/a: no OOF cache"
    Ab = c.get("Abar")
    if Ab is None and c.get("p") is not None: Ab = np.zeros((K, K)); np.add.at(Ab, y, c["p"]); Ab /= np.maximum(np.bincount(y, minlength=K)[:, None], 1)
    if Ab is not None: A0 = Ab.copy(); np.fill_diagonal(A0, 0); T["ClassMeanKernel"] = S.sim_labels(A0)
    else: T["ClassMeanKernel"] = "n/a: no per-query P stored"
    rows = {}; keep = {}
    for m, L in T.items():
        if isinstance(L, str): rows[m] = dict(undefined=L); continue
        pp = parts(L, c); rows[m] = {r: float(nmi(tr, pr)) for r, (lv, tr, pr) in pp.items()}
        if spec in [tuple(s) for s in E6_SETTINGS] and (m in E6_METHODS or m.startswith("L2H_TURTLE")): keep[m] = {r: (lv.tolist(), tr.tolist(), np.asarray(pr).tolist()) for r, (lv, tr, pr) in pp.items()}
    chance = {}
    if "undefined" not in rows["DCH2"]:
        for r, (lv, tr, pr) in parts(T["DCH2"], c).items(): rg = np.random.default_rng(0); z = np.array([nmi(tr, rg.permutation(pr)) for _ in range(1000)]); chance[r] = [float(z.mean()), float(np.percentile(z, 95))]
    out = dict(spec=list(spec), A=int(act.sum()), K=K, rows=rows, chance=chance)
    if keep: json.dump(keep, open(f"{W}/parts_{'_'.join(map(str, spec))}.json", "w"))
    print(spec, "A", out["A"], {m: round(float(np.mean(list(v.values()))), 3) for m, v in rows.items() if "undefined" not in v and m in ("DCH2", "CentroidLinkage", "Centroid_ward", "Centroid_csls", "ClassMeanKernel", "ConfSim_avg")}, f"{time.time() - t:.0f}s", flush=True)
    return out
def cachel2h():
    """Cache-L2H diagnosis, CIFAR fused gamma 5: leaf agreement and first-20-merge overlap with Raw."""
    T, c = S.method_trees("cifar", "fused", 5); K = 100; P = c["P"]; Lr = T["Raw"]; Lc = S.cache_l2h(P, False); Ll = S.cache_l2h(P, True)
    def merges(L, m=20):
        out = []; prev = {i: (i,) for i in range(K)}
        for k in range(K - 1, K - 1 - m, -1):
            lab = L[k]; g = [tuple(np.flatnonzero(lab == v)) for v in np.unique(lab)]; new = [x for x in g if x not in prev.values()]; out += [frozenset(x) for x in new]; prev = dict(enumerate(g))
        return set(out)
    mr = merges(Lr); r = dict(leaf_assignment="Cache-L2H uses the cache argmax as leaf assignment; Raw uses the same argmax for Q, so leaf assignments are identical by construction", argmax_agree=1.0)
    for nm, L in (("CacheL2H_P", Lc), ("CacheL2H_logP", Ll)): mm = merges(L); r[nm] = dict(first20_overlap_with_Raw=len(mm & mr), first20=len(mm))
    json.dump(r, open(H + "/e3_cachel2h.json", "w"), indent=1); print("CACHEL2H", r)
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "prep":
        ks = [k for k in fixed_keys() if os.environ.get("ONLY", "") in k]
        light = [k for k in ks if not k.startswith(("imagenet", "inat"))]; heavy = [k for k in ks if k.startswith(("imagenet", "inat"))]
        with Pool(int(os.environ.get("NP", 8))) as p: p.map(prep, light, chunksize=1)
        with Pool(int(os.environ.get("NPH", 2))) as p: p.map(prep, heavy, chunksize=1)
        print("PREP_DONE")
    elif w == "points":
        sp = e1.specs(); only = os.environ.get("ONLY")
        if only: sp = [s for s in sp if s[0] == only]
        with Pool(int(os.environ.get("NP", 12))) as p: R = p.map(point, sorted(sp, key=lambda s: s[0] not in ("imagenet", "inat")), chunksize=1)
        json.dump(R, open(f"{H}/seen_points{'_' + only if only else ''}.json", "w"), indent=1); print("POINTS_DONE", len(R))
    elif w == "cachel2h": cachel2h()
