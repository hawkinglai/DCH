"""E1 (RULES_E1.md): null x norm x tree grid, point estimates and paired bootstrap. CPU only; reads existing caches; frozen dch2 is imported, never edited."""
import sys, os, json, time; os.environ.setdefault("OMP_NUM_THREADS", "2"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "2"); sys.dont_write_bytecode = True
import numpy as np
A2 = os.environ["DCH_WORK"] + "/phaseA2"; PB = os.environ["DCH_WORK"] + "/phaseB"; H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, A2); sys.path.append(os.environ["DCH_PCFH"] + "/src"); sys.path.append(os.environ["DCH_WORK"] + "/smoke_02b")
from dch2.frozen import *; from dch2.core import residual, normalise, tree_labels, ipf, nmi; from dch2.active_tree import active_tree_labels
from scipy.sparse import csr_matrix; from multiprocessing import Pool
EPS = 1e-12; NULLS = ("none", "eq8", "masked", "QI-micro", "QI-macro", "QI-Pearson", "LogLift"); NORMS = ("debias-only", "row-max", "row-L2"); TREES = ("plain", "C")
DCH = "QI-micro|row-L2|C"; KEY = [DCH, "eq8|row-L2|C", "masked|row-L2|C", "none|row-L2|C", "LogLift|row-L2|C", "QI-micro|row-max|C", "eq8|row-max|C", "QI-macro|row-L2|C", "QI-Pearson|row-L2|C", "none|debias-only|C"]
def resid(Q, n, pi, null):
    K = len(n); Qm = q_from(Q, n)
    if null == "none": R = Qm.copy()
    elif null == "LogLift": R = np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pi[None] + EPS)), 0)); R[n == 0] = 0
    elif null == "QI-Pearson":
        act = np.flatnonzero(n > 0); T = Q[act].copy(); T[np.arange(len(act)), act] = 0; E, _ = ipf((T, act)); Z = np.where(E > 0, (T - E) / np.sqrt(np.where(E > 0, E, 1.0)), 0.0); R = np.zeros((K, K)); R[act] = np.maximum(Z, 0); np.fill_diagonal(R, 0)
    else: R = residual(Q, n, pi, null)[0]
    return R, Qm
def trees(Q, n, pi, keys=None):
    out = {}; act2 = (n > 0).sum() >= 2
    for nl in NULLS:
        for no in NORMS:
            ks = [f"{nl}|{no}|{t}" for t in TREES if keys is None or f"{nl}|{no}|{t}" in keys]
            if not ks: continue
            try: R, Qm = resid(Q, n, pi, nl); Rh = normalise(R, no)
            except Exception as e: out.update({k: f"{type(e).__name__}: {e}" for k in ks}); continue
            for k in ks:
                try:
                    if not act2: raise FloatingPointError("|A|<2")
                    out[k] = tree_labels(Rh) if k.endswith("plain") else active_tree_labels(Rh, n, Q=Qm)[0]
                except Exception as e: out[k] = f"{type(e).__name__}: {e}"
    return out
def wstats(p, q, h, w, K):
    N = len(h); M = csr_matrix((w, (h, np.arange(N))), shape=(K, N)); return np.asarray(M @ q), np.bincount(h, weights=w, minlength=K), (p * w[:, None]).sum(0) / w.sum()
def suff(p):
    h = p.argmax(1); q = p.copy(); q[np.arange(len(p)), h] = 0; r = q.sum(1, keepdims=True)
    if np.any(r <= 0): raise FloatingPointError("zero residual")
    return h, q / r
# ---------------- adapters: each returns dict(Q, n, pi, score(L, act) -> dict, [p, q, h for bootstrap]) ----------------
def small(ds, rep, g):
    """CIFAR / CUB. rep 'fused' = DINOv2+CLIP (Phase A2); others = fp32 SigLIP / ConvNeXt (Phase B)."""
    import small_main as S
    if rep == "fused": p, v = S.prob(ds, "fused", g, "tr"), S.prob(ds, "fused", g, "va"); par = S.parents(ds); y, yv = S.lab(ds, "train"), S.lab(ds, "val"); K, Kc = S.CFG[ds][1:]
    else:
        sys.path.insert(0, PB); import b2_img32 as B; p, v = B.P(ds, rep, g, "tr"), B.P(ds, rep, g, "va"); y, yv, par = B.labels(ds); K, Kc = B.CF[ds]["K"], B.CF[ds]["Kc"]
    leaf = v.argmax(1); h, q = suff(p); Q, n, pi = wstats(p, q, h, np.ones(len(h)), K)
    def score(L, act): lab_, _ = labels_at(L, Kc); return dict(cls=float(nmi(par, lab_)), smp=float(nmi(par[yv], lab_[leaf])), dpA=float(dp_on_A(L, act, par)), K_eff=int(len(np.unique(lab_))))
    return dict(Q=Q, n=n, pi=pi, p=p, q=q, h=h, K=K, score=score)
def wos(rep, g):
    sys.path.insert(0, PB); import b2_text_img as B; p, v = B.P("wos", rep, g, "tr"), B.P("wos", rep, g, "va"); y, yv, par = B.labels("wos"); K, Kc = 134, 7; leaf = v.argmax(1); h, q = suff(p); Q, n, pi = wstats(p, q, h, np.ones(len(h)), K)
    def score(L, act): lab_, _ = labels_at(L, Kc); return dict(cls=float(nmi(par, lab_)), smp=float(nmi(par[yv], lab_[leaf])), dpA=float(dp_on_A(L, act, par)), K_eff=int(len(np.unique(lab_))))
    return dict(Q=Q, n=n, pi=pi, p=p, q=q, h=h, K=K, score=score)
def three(ds, kern, g):
    sys.path.insert(0, PB + "/eval3d"); import eval3d as E3; c = E3.ctx(ds, kern, g); Q, n, pi = wstats(c["p"], c["q"], c["h"], np.ones(len(c["h"])), c["K"])
    def score(L, act): d = E3.score(L, c, act, full=False); return d
    return dict(Q=Q, n=n, pi=pi, p=c["p"], q=c["q"], h=c["h"], K=c["K"], score=score)
def inat(reg, seed, g):
    W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"; LV = {"order": 273, "class": 51, "phylum": 13}; yv = np.load(W2 + "/inat_yv.npy"); PAR = {l: np.load(f"{W2}/inat_par_{l}.npy") for l in LV}
    if g in (5, 50) and reg == "mpf300":
        import inat_main as I; c = I.per_query(reg, seed, g, "sum"); Q, n, pi, leaf = c["Q"], c["n"], c["pi"], c["leaf"]
    else:
        sys.path.insert(0, PB); import b1_merge as M; gt, R = ("50-100-200", 8) if reg == "inatfull" else ("50-100-200", 1); o = M.merge(reg, seed, gt, R)[f"g{g}_fused"]; N = len(M.lab(reg, seed)[0]); Q, n, pi, leaf = o["Q"], o["n"], o["pi"] / N, o["vp"]
    def score(L, act):
        e = {}
        for l, kk in LV.items(): la, _ = labels_at(L, kk); p = PAR[l]; e[l] = dict(cls=float(nmi(p, la)), smp=float(nmi(p[yv], la[leaf])), dpA=float(dp_on_A(L, act, p)))
        for m in ("cls", "smp", "dpA"): e[m] = float(np.mean([e[l][m] for l in LV]))
        return e
    return dict(Q=Q, n=n, pi=pi, K=1103, score=score)
def imagenet(g):
    import imeval as I
    if g <= 20: z = np.load(f"{A2}/work/imnet_g{g}.npz"); Q, n, pi, vp = z["Q"], z["n"], z["pi"], z["val_pred"].astype(int)
    else:
        sys.path.insert(0, PB); import b1_merge as M; o = M.merge("imagenet", 0, "20-35-50-75", 8)[f"g{g}_fused"]; N = len(M.lab("imagenet", 0)[0]); Q, n, pi, vp = o["Q"], o["n"], o["pi"] / N, o["vp"]
    yv = np.load(f"{A2}/work/imnet_labels.npz")["yv"]; AO = I.REFS["artifact_organism"][0]
    def score(L, act, dp=True):
        e = I.evaluate(L, act, vp, yv, dp=dp); r = {x: dict(cls=e[x]["cls"], smp=e[x]["smp"], **({"dpA": e[x]["dpA"]} if dp else {})) for x in I.ORDER}
        r.update(cls=e["mean_cls"], smp=e["mean_smp"], floor=e["floor_cls"], cls5=float(np.mean([e[x]["cls"] for x in I.ORDER if x != "artifact_organism"])), smp5=float(np.mean([e[x]["smp"] for x in I.ORDER if x != "artifact_organism"])))
        if dp: r["dpA"] = float(np.mean([e[x]["dpA"] for x in I.ORDER]))
        r["ao_sizes"] = sorted(np.bincount(np.unique(L[2][AO], return_inverse=True)[1]).tolist(), reverse=True); return r
    return dict(Q=Q, n=n, pi=pi, K=1000, score=score)
def make(spec):
    kind, *a = spec; return {"small": small, "wos": wos, "three": three, "inat": inat, "imagenet": imagenet}[kind](*a)
def points_job(spec):
    t = time.time()
    try: c = make(spec)
    except Exception as e: return dict(spec=spec, undefined=f"{type(e).__name__}: {e}")
    act = c["n"] > 0; T = trees(c["Q"], c["n"], c["pi"]); rows = {k: (dict(undefined=L) if isinstance(L, str) else c["score"](L, act)) for k, L in T.items()}
    d = rows.get(DCH, {}); print(spec, "A", int(act.sum()), "DCH", {m: round(d[m], 3) for m in ("cls", "smp") if m in d}, "eq8L2C", {m: round(rows["eq8|row-L2|C"].get(m, float("nan")), 3) for m in ("cls", "smp") if "undefined" not in rows["eq8|row-L2|C"]}, f"{time.time() - t:.0f}s", flush=True)
    return dict(spec=list(spec), A=int(act.sum()), K=c["K"], rows=rows)
_C = {}
def boot_job(a):
    spec, rng = a; key = tuple(spec)
    if key not in _C: _C.clear(); _C[key] = make(spec)
    c = _C[key]; N = len(c["h"]); res = []
    for s in rng:
        w = np.random.default_rng([7, s]).multinomial(N, np.full(N, 1 / N)).astype(float); Q, n, pi = wstats(c["p"], c["q"], c["h"], w, c["K"]); act = n > 0; T = trees(Q, n, pi, KEY); row = {}
        for k, L in T.items():
            if isinstance(L, str): row[k] = None
            else: d = c["score"](L, act); row[k] = [d["cls"], d["smp"], d["dpA"]]
        res.append(row)
    return list(spec), rng.start, res
def specs():
    P = [("imagenet", g) for g in (1, 2, 3, 5, 7, 10, 15, 20, 35, 50, 75)]
    P += [("small", ds, rep, g) for ds, gs in (("cifar", (5, 21)), ("cub", (5, 75))) for rep in ("fused", "siglip", "cnx_ft", "siglip+cnx_ft") for g in gs]
    P += [("inat", "mpf300", s, g) for s in (0, 1, 2, 3, 42) for g in (5, 50, 100, 200)] + [("inat", "inatfull", 0, g) for g in (50, 100, 200)]
    P += [("wos", r, g) for r in ("bge", "e5", "fused") for g in (1, 2, 5, 10, 20, 50, 100)]
    P += [("three", ds, k, g) for ds in ("shapenet55", "modelnet40") for k in ("sum", "mean") for g in (5, 50, 200, 1000, 2000, 5000)]
    return P
def boot_specs():
    B = [("small", ds, rep, g) for ds, gs in (("cifar", (5, 21)), ("cub", (5, 75))) for rep in ("fused", "siglip", "cnx_ft", "siglip+cnx_ft") for g in gs]
    B += [("wos", r, g) for r, gs in (("bge", (5, 50)), ("e5", (5, 100)), ("fused", (5, 50))) for g in gs]
    B += [("three", ds, k, g) for ds in ("shapenet55", "modelnet40") for k, g in (("sum", 2000), ("sum", 5000), ("mean", 50), ("mean", 200), ("mean", 2000), ("mean", 5000))]
    return B
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "points":
        S_ = specs(); only = os.environ.get("ONLY")
        if only: S_ = [s for s in S_ if s[0] == only]
        with Pool(int(os.environ.get("NP", 16))) as p: R = p.map(points_job, sorted(S_, key=lambda s: s[0] != "imagenet" and s[0] != "inat"), chunksize=1)
        json.dump(R, open(f"{H}/e1_points{'_' + only if only else ''}.json", "w"), indent=1); print("POINTS_DONE", len(R))
    if w == "boot":
        nb = int(os.environ.get("NB", 1000)); J = [(s, range(i, min(i + 100, nb))) for s in boot_specs() for i in range(0, nb, 100)]
        with Pool(int(os.environ.get("NP", 24))) as p: R = p.map(boot_job, J, chunksize=1)
        o = {}
        for sp, st, r in sorted(R, key=lambda x: (str(x[0]), x[1])): o.setdefault("|".join(map(str, sp)), []).extend(r)
        json.dump(o, open(f"{H}/e1_boot.json", "w")); print("BOOT_DONE", {k: len(v) for k, v in o.items()})
