"""RULES_05 Part A (H2 scoring), B4 (indicator test), D2 (long-tail rule on ScanNet200). Reads H2 coarse labels: run only after FROZEN_05 + amendment 1.
Usage: eval_h2.py caches | points | boot   (env stc, CPU)."""
import sys, os, json, csv, time; os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); sys.dont_write_bytecode = True
import numpy as np
A2 = os.environ["DCH_WORK"] + "/phaseA2"; PB = os.environ["DCH_WORK"] + "/phaseB"; PC = os.environ["DCH_WORK"] + "/phaseC"; H = os.path.dirname(os.path.abspath(__file__)); F = H + "/feat"; W = H + "/work"; os.makedirs(W, exist_ok=True)
sys.path.insert(0, A2); sys.path.insert(0, PC); sys.path.insert(0, PB + "/eval3d"); sys.path.append(os.environ["DCH_PCFH"] + "/src")
from dch2.frozen import *; from dch2.core import stable_probs, nmi, linkage, fcluster, squareform; from scipy.sparse import csr_matrix; from multiprocessing import Pool
import e1; from eval3d import induced, dp_scored; import small_main as S; from pcfh_split import folds
EPS = 1e-12
# ---------------- data ----------------
def rn(p): p = np.asarray(p, np.float64); return p / p.sum(1, keepdims=True)
def wn_groups(names_synsets):
    """Frozen 04c rule: longest hypernym path, depth 6, groups >= 2; None synset -> orphan."""
    sys.path.insert(0, PB); import coarse_map as CM; CM.MODE = "longest"; path = CM.path; from nltk.corpus import wordnet as wn
    g = [None if s is None else (lambda p: p[6] if len(p) > 6 else p[-1])(path(wn.synset(s) if isinstance(s, str) else s)) for s in names_synsets]; G = sorted({x for x in g if x and g.count(x) >= 2}); return np.array([G.index(x) if x in G else -1 for x in g]), G
def bins_groups(labels, catch=()):
    G = sorted({x for x in labels if x not in catch and labels.count(x) >= 2}); return np.array([G.index(x) if x in G else -1 for x in labels]), G
SONN = ["bag", "bin", "box", "cabinet", "chair", "desk", "display", "door", "shelf", "table", "bed", "pillow", "sink", "sofa", "toilet"]   # official ScanObjectNN label order (amendment 1)
SONN_SYN = dict(bag=("o", 2773838), bin=("o", 2747177), cabinet=("o", 2933112), chair=("o", 3001627), display=("o", 3211117), table=("o", 4379243), bed=("o", 2818832), pillow=("o", 3938244), sofa=("o", 4256520), desk="desk.n.01", door="door.n.01", sink="sink.n.01", toilet="toilet.n.02", box="box.n.01", shelf="shelf.n.01")
def dataset(name):
    """Returns dict(reps={rep: [component names]}, X={comp: (train, val)}, y, yv, K, refs={ref: (parent array with -1 orphans, primary flag)}, grid, kind)."""
    if name == "aircraft":
        A = F + "/aircraft"; h = json.load(open(A + "/hierarchy.json")); V = h["variants"]; y, yv = np.load(A + "/trainval_y.npy"), np.load(A + "/test_y.npy")
        pm, _ = bins_groups([h["manufacturer"][v] for v in V]); pf, _ = bins_groups([h["family"][v] for v in V])
        return dict(kind="2d", K=100, y=y, yv=yv, X={c: (np.load(f"{A}/{c}_trainval.npy"), np.load(f"{A}/{c}_test.npy")) for c in ("dinov2", "clip")}, reps={"fused": ["dinov2", "clip"], "dinov2": ["dinov2"], "clip": ["clip"]}, main_reps=["fused"], refs={"manufacturer": pm, "family": pf}, primary=["manufacturer", "family"], grid=(1, 2, 5, 10, 20, 50))
    if name == "20ng":
        N = F + "/20ng"; names = json.load(open(N + "/data.json"))["names"]; y, yv = np.load(N + "/train_y.npy"), np.load(N + "/test_y.npy")
        subj = ["computers" if n.startswith("comp.") else "recreation" if n.startswith("rec.") else "science" if n.startswith("sci.") else "politics" if n.startswith("talk.politics") else "religion" if n in ("talk.religion.misc", "alt.atheism", "soc.religion.christian") else "forsale" for n in names]
        ps, _ = bins_groups(subj); pp, _ = bins_groups([n.split(".")[0] for n in names])
        return dict(kind="2d", K=20, y=y, yv=yv, X={c: (np.load(f"{N}/{c}_train.npy"), np.load(f"{N}/{c}_test.npy")) for c in ("bge", "e5")}, reps={"bge": ["bge"], "e5": ["e5"], "fused": ["bge", "e5"]}, main_reps=["bge", "e5", "fused"], refs={"subject": ps, "prefix": pp}, primary=["subject"], grid=(1, 2, 5, 10, 20, 50, 100))
    if name == "scannet200":
        Sd = F + "/scannet200"; M = json.load(open(F + "/scannet200_index_map.json")); y0, yv0 = np.load(Sd + "/train_y.npy"), np.load(Sd + "/val_y.npy"); keep = [k for k in sorted(np.unique(y0)) if (y0 == k).sum() >= 5]; m = {k: i for i, k in enumerate(keep)}
        tsv = list(csv.DictReader(open(os.environ["DCH_DATA"] + "/datasets/ScanNet_v2/scannetv2-labels.combined.tsv"), delimiter="\t")); cats = [M[str(k)]["category"] for k in keep]
        def row(c): r = [x for x in tsv if x["raw_category"] == c] or [x for x in tsv if x["category"] == c]; return r[0]
        syn = [row(c)["wnsynsetkey"] or None for c in cats]; pw, _ = wn_groups(syn); pn, _ = bins_groups([row(c)["nyu40class"] for c in cats], catch=("otherfurniture", "otherprop", "otherstructure"))
        tr = np.isin(y0, keep); va = np.isin(yv0, keep); Xt, Xv = np.load(Sd + "/train.npy"), np.load(Sd + "/val.npy")
        return dict(kind="3d", K=len(keep), y=np.array([m[k] for k in y0[tr]]), yv=np.array([m[k] for k in yv0[va]]), X={"tfcw": (Xt[tr], Xv[va])}, reps={"tfcw": ["tfcw"]}, main_reps=["tfcw"], refs={"wordnet": pw, "nyu40": pn}, primary=["wordnet"], grid=(5, 50, 200, 1000, 2000, 5000), categories=cats, synsets=syn)
    if name.startswith("sonn"):
        var = name.split("_", 1)[1]; Sd = F + "/scanobjectnn"; from nltk.corpus import wordnet as wn
        syn = [wn.synset_from_pos_and_offset("n", v[1]) if isinstance(v, tuple) else wn.synset(v) for v in (SONN_SYN[n] for n in SONN)]; pw, _ = wn_groups(syn)
        return dict(kind="3d", K=15, y=np.load(f"{Sd}/{var}_train_y.npy"), yv=np.load(f"{Sd}/{var}_test_y.npy"), X={"tfcw": (np.load(f"{Sd}/{var}_train.npy"), np.load(f"{Sd}/{var}_test.npy"))}, reps={"tfcw": ["tfcw"]}, main_reps=["tfcw"], refs={"wordnet": pw}, primary=["wordnet"], grid=(5, 50, 200, 1000, 2000, 5000))
    if name == "mn40_pointmae":
        Pm = F + "/pointmae"; g = np.array([c["group_index"] for c in json.load(open(PB + "/eval3d/coarse_maps_FROZEN.json"))["modelnet40"]["classes"]])
        return dict(kind="3d", K=40, y=np.load(Pm + "/modelnet40_train_y.npy"), yv=np.load(Pm + "/modelnet40_test_y.npy"), X={"pointmae": (np.load(Pm + "/modelnet40_train.npy"), np.load(Pm + "/modelnet40_test.npy"))}, reps={"pointmae": ["pointmae"]}, main_reps=["pointmae"], refs={"wordnet": g}, primary=["wordnet"], grid=(5, 50, 200, 1000, 2000, 5000))
DATASETS = ["aircraft", "20ng", "scannet200", "sonn_obj_bg", "sonn_obj_only", "mn40_pointmae"]
# ---------------- caches (frozen kernel, CPU) ----------------
def cache_job(a):
    name, comp, g, what = a; f = f"{W}/{name}_{comp}_g{g}_{what}.npy"
    if os.path.exists(f): return
    d = dataset(name); Xt, Xv = d["X"][comp]; y = d["y"]; K = d["K"]; t = time.time()
    if what == "tr": out = stable_probs(Xt, Xt, y, g, K, loo=True)
    elif what == "va": out = stable_probs(Xv, Xt, y, g, K)
    else:
        out = np.zeros((len(y), K), np.float32)
        for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); out[hold] = stable_probs(Xt[hold], Xt[fit], y[fit], g, K)
    np.save(f, out.astype(np.float32)); print("cache", name, comp, g, what, f"{time.time() - t:.0f}s", flush=True)
def cache_specs():
    J = []; only = os.environ.get("DS_ONLY")
    for n in (only.split(",") if only else DATASETS):
        d = dataset(n)
        for c in d["X"]:
            for g in d["grid"]: J += [(n, c, g, w) for w in ("tr", "va", "oof")]
    return J
# ---------------- probabilities for one point ----------------
def probs(d, rep, g, kern, what):
    y = d["y"]; K = d["K"]; Nc = np.bincount(y, minlength=K).astype(float); out = []
    for c in d["reps"][rep]:
        p = np.load(f"{W}/{d['name']}_{c}_g{g}_{what}.npy").astype(np.float64)
        if kern == "mean":
            if what == "tr": Nt = np.repeat(Nc[None], len(y), 0); Nt[np.arange(len(y)), y] -= 1; p = p / np.maximum(Nt, 1e-300) * (Nt > 0)
            elif what == "va": p = p / Nc
            else:
                for hold in folds(y): p[hold] /= np.maximum(np.bincount(np.delete(y, hold), minlength=K), 1e-300)
        out.append(rn(p))
    return out[0] if len(out) == 1 else fuse(*out)
def feat(d, rep, part):
    i = 0 if part == "train" else 1; return np.concatenate([np.asarray(d["X"][c][i], np.float64) / np.linalg.norm(d["X"][c][i], axis=1, keepdims=True) for c in d["reps"][rep]], 1)
def centroid_trees(X, y, K):
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); T = {}
    def cents(Z): C = np.zeros((K, Z.shape[1])); np.add.at(C, y, Z); C /= np.maximum(np.bincount(y, minlength=K)[:, None], 1); return C
    C = cents(Xn); Cn = C / np.linalg.norm(C, axis=1, keepdims=True); T["CentroidLinkage"] = S.sim_labels(Cn @ Cn.T)
    Xc = Xn - Xn.mean(0); Cc = cents(Xc); Cc /= np.linalg.norm(Cc, axis=1, keepdims=True); T["Centroid_centred"] = S.sim_labels(Cc @ Cc.T)
    Z = linkage(Cn, method="ward"); T["Centroid_ward"] = {k: fcluster(Z, k, "maxclust") - 1 for k in range(K, 1, -1)}
    Sm = Cn @ Cn.T; k = min(10, K - 1); r = np.sort(np.where(np.eye(K, dtype=bool), -9, Sm), 1)[:, -k:].mean(1); T["Centroid_csls"] = S.sim_labels(2 * Sm - r[:, None] - r[None])
    return T
def trees_for(d, rep, g, kern, p, h, n, Q, pi, Qm):
    K = d["K"]; y = d["y"]; T = {}
    for k, L in e1.trees(Q, n, pi, ["QI-micro|row-L2|C", "eq8|row-L2|C", "none|row-L2|C", "none|debias-only|plain", "LogLift|debias-only|plain", "none|debias-only|C", "LogLift|debias-only|C"]).items(): T[k] = L
    T = {{"QI-micro|row-L2|C": "DCH2", "eq8|row-L2|C": "GP_rowL2_C", "none|row-L2|C": "none_rowL2_C", "none|debias-only|plain": "Raw", "LogLift|debias-only|plain": "LogLift", "none|debias-only|C": "Raw_C", "LogLift|debias-only|C": "LogLift_C"}[k]: v for k, v in T.items()}
    T.update(centroid_trees(feat(d, rep, "train"), y, K)); C = S.conf(y, h, K); T["ConfSim_avg"] = S.conf_labels(C, "average"); o = probs(d, rep, g, kern, "oof").argmax(1); T["ConfCache_OOF"] = S.conf_labels(S.conf(y, o, K))
    X = feat(d, rep, "train"); cp = np.empty(len(y), int)
    for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); cp[hold] = S.centroid_pred(X[fit], y[fit], X[hold], K)
    T["ConfCentroid_OOF"] = S.conf_labels(S.conf(y, cp, K)); return T, o, cp
def score(L, d, act, leaf, full=True):
    out = {}
    for ref, par in d["refs"].items():
        sc = np.flatnonzero(par >= 0); Kc = int(par.max() + 1); l = induced(L, sc, Kc); pos = np.full(d["K"], -1); pos[sc] = np.arange(len(sc)); m = (par[d["yv"]] >= 0) & (pos[leaf] >= 0)
        r = dict(cls=float(nmi(par[sc], l)), smp=float(nmi(par[d["yv"][m]], l[pos[leaf[m]]])) if m.any() else float("nan"), dpA=float(dp_scored(L, act, par)))
        if full: r.update(K_eff=int(l.max() + 1), smp_cov=float(m.mean()), part=l.tolist())
        out[ref] = r
    for k in ("cls", "smp", "dpA"): out[k] = float(np.mean([out[r][k] for r in d["primary"]]))
    return out
def point(a):
    name, rep, g, kern = a; d = dataset(name); d["name"] = name; t = time.time()
    try:
        p = probs(d, rep, g, kern, "tr"); h = p.argmax(1); q = p.copy(); q[np.arange(len(p)), h] = 0; r = q.sum(1, keepdims=True)
        if np.any(r <= 0): raise FloatingPointError(f"{int((r <= 0).sum())} zero-residual rows")
        q /= r; Q, n, pi = e1.wstats(p, q, h, np.ones(len(h)), d["K"]); Qm = q_from(Q, n); act = n > 0
        if act.sum() < 2: raise FloatingPointError("|A|<2")
    except FloatingPointError as e: return dict(name=name, rep=rep, g=g, kernel=kern, undefined=str(e))
    leaf = probs(d, rep, g, kern, "va").argmax(1); T, o, cp = trees_for(d, rep, g, kern, p, h, n, Q, pi, Qm); K = d["K"]; y = d["y"]; Nc = np.bincount(y, minlength=K)
    rows = {m: (dict(undefined=L) if isinstance(L, str) else score(L, d, act, leaf)) for m, L in T.items()}
    mac = lambda a_, b_, c_: float(np.mean([(a_[b_ == k] == k).mean() for k in range(K) if c_[k]]))
    chance = {}
    if "part" in rows["DCH2"].get(d["primary"][0], {}):
        for ref in d["refs"]:
            par = d["refs"][ref]; l = np.array(rows["DCH2"][ref]["part"]); t0 = par[par >= 0]; rg = np.random.default_rng(0); z = np.array([nmi(t0, rg.permutation(l)) for _ in range(1000)]); chance[ref] = [float(z.mean()), float(np.percentile(z, 95))]
    out = dict(name=name, rep=rep, g=g, kernel=kern, A=int(act.sum()), K=K, empty_pct=float(100 * (~act).mean()), loo_macro=mac(h, y, Nc), loo_micro=float((h == y).mean()), val_micro=float((leaf == d["yv"]).mean()), offent=float(np.mean(-(rn(q) * np.log(np.maximum(rn(q), 1e-300))).sum(1)) / np.log(K - 1)), chance=chance, rows=rows)
    print(name, rep, g, kern, "A", out["A"], {m: round(v["cls"], 3) for m, v in rows.items() if "cls" in v}, f"{time.time() - t:.0f}s", flush=True); return out
def point_specs():
    P = []
    for n in DATASETS:
        d = dataset(n); ks = ("sum", "mean") if d["kind"] == "3d" else ("sum",)
        P += [(n, r, g, k) for r in d["reps"] for g in d["grid"] for k in ks]
    return P
# ---------------- bootstrap at the pre-registered points ----------------
BOOTM = ["GP_rowL2_C", "none_rowL2_C", "Raw", "LogLift", "Raw_C", "LogLift_C", "ConfSim_avg", "ConfCache_OOF", "ConfCentroid_OOF"]
_C = {}
def boot_job(a):
    (name, rep, g, kern), rng = a
    if (name, rep, g, kern) not in _C:
        _C.clear(); d = dataset(name); d["name"] = name; p = probs(d, rep, g, kern, "tr"); h = p.argmax(1); q = p.copy(); q[np.arange(len(p)), h] = 0; q /= q.sum(1, keepdims=True)
        X = feat(d, rep, "train"); fixed = centroid_trees(X, d["y"], d["K"]); o = probs(d, rep, g, kern, "oof").argmax(1); cp = np.empty(len(d["y"]), int)
        for hold in folds(d["y"]): fit = np.setdiff1d(np.arange(len(d["y"])), hold); cp[hold] = S.centroid_pred(X[fit], d["y"][fit], X[hold], d["K"])
        _C[(name, rep, g, kern)] = (d, p, q, h, o, cp, fixed, probs(d, rep, g, kern, "va").argmax(1))
    d, p, q, h, o, cp, fixed, leaf = _C[(name, rep, g, kern)]; K = d["K"]; y = d["y"]; N = len(h); res = []
    for s in rng:
        w = np.random.default_rng([7, s]).multinomial(N, np.full(N, 1 / N)).astype(float); Q, n, pi = e1.wstats(p, q, h, w, K); act = n > 0; T = {}
        for k, L in e1.trees(Q, n, pi, ["QI-micro|row-L2|C", "eq8|row-L2|C", "none|row-L2|C", "none|debias-only|plain", "LogLift|debias-only|plain", "none|debias-only|C", "LogLift|debias-only|C"]).items(): T[{"QI-micro|row-L2|C": "DCH2", "eq8|row-L2|C": "GP_rowL2_C", "none|row-L2|C": "none_rowL2_C", "none|debias-only|plain": "Raw", "LogLift|debias-only|plain": "LogLift", "none|debias-only|C": "Raw_C", "LogLift|debias-only|C": "LogLift_C"}[k]] = L
        cf = lambda z: np.bincount(y * K + z, weights=w, minlength=K * K).reshape(K, K)
        try: T["ConfSim_avg"] = S.conf_labels(cf(h), "average")
        except Exception as e: T["ConfSim_avg"] = str(e)
        try: T["ConfCache_OOF"] = S.conf_labels(cf(o))
        except Exception as e: T["ConfCache_OOF"] = str(e)
        try: T["ConfCentroid_OOF"] = S.conf_labels(cf(cp))
        except Exception as e: T["ConfCentroid_OOF"] = str(e)
        T.update(fixed); row = {}
        for m, L in T.items():
            if isinstance(L, str): row[m] = None
            else: sc = score(L, d, act, leaf, full=False); row[m] = [sc["cls"], sc["smp"], sc["dpA"]]
        res.append(row)
    return [name, rep, g, kern], rng.start, res
def boot_specs(R):
    B = []
    for n in DATASETS:
        rs = [r for r in R if r["name"] == n and "rows" in r]; d = dataset(n)
        if d["kind"] == "2d":
            for rep in d["main_reps"]:
                x = [r for r in rs if r["rep"] == rep]; gs = sorted({5, max(x, key=lambda r: r["loo_macro"])["g"]}); B += [(n, rep, g, "sum") for g in gs]
        else: B += [(n, d["main_reps"][0], g, k) for k, g in (("sum", 2000), ("sum", 5000), ("mean", 50), ("mean", 200))]
    return B
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "caches":
        with Pool(int(os.environ.get("NP", 16))) as p: p.map(cache_job, cache_specs(), chunksize=1)
        print("CACHES_DONE")
    if w == "points":
        with Pool(int(os.environ.get("NP", 16))) as p: R = p.map(point, point_specs(), chunksize=1)
        json.dump(R, open(H + "/h2_points.json", "w")); print("POINTS_DONE", len(R))
    if w == "boot":
        R = json.load(open(H + "/h2_points.json")); nb = int(os.environ.get("NB", 1000)); J = [(s, range(i, min(i + 100, nb))) for s in boot_specs(R) for i in range(0, nb, 100)]
        with Pool(int(os.environ.get("NP", 20))) as p: Rb = p.map(boot_job, J, chunksize=1)
        o = {}
        for sp, st, r in sorted(Rb, key=lambda x: (str(x[0]), x[1])): o.setdefault("|".join(map(str, sp)), []).extend(r)
        json.dump(o, open(H + "/h2_boot.json", "w")); print("BOOT_DONE", {k: len(v) for k, v in o.items()})
