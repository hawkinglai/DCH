"""3D coarse evaluation (RULES_04c.md). Usage: eval3d.py oof | points | boot | cases. FAKE=1 shuffles the coarse labels (debug only)."""
import sys, os, json, time, warnings; os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4"); sys.dont_write_bytecode = True
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); B0 = os.path.dirname(H); A2 = "/home/p2109416/dch_mlj_work/phaseA2"; sys.path.insert(0, A2); sys.path.append("/home/p2109416/STP-project/PCFH/src")
from dch2.frozen import *; from dch2.core import nmi, stable_probs, linkage, fcluster, squareform; from sklearn.metrics import adjusted_rand_score as ari; from scipy.sparse import csr_matrix; from multiprocessing import Pool; import small_main as S; from pcfh_split import folds
F, W, FK = B0 + "/tfcw_standalone/feat", B0 + "/work3d", os.environ.get("FAKE") == "1"; OUT = H + ("/fake" if FK else ""); os.makedirs(OUT, exist_ok=True); EPS = 1e-12; DS = ("shapenet55", "modelnet40"); GS = (5, 50, 200, 1000, 2000, 5000); BOOT = [("sum", 2000), ("sum", 5000), ("mean", 50), ("mean", 200), ("mean", 2000), ("mean", 5000)]
def lab(ds): return np.load(f"{F}/{ds}_train_y.npy").astype(int), np.load(f"{F}/{ds}_test_y.npy").astype(int)
def cmap(ds):
    m = json.load(open(H + "/coarse_maps_FROZEN.json"))[ds]; g = np.array([c["group_index"] for c in m["classes"]])
    if FK: g = np.random.default_rng(123).permutation(g)
    return g, m["num_groups"], m
def oof_job(a):
    ds, g = a; f = f"{W}/{ds}_g{g}_oof.npy"; t = time.time()
    if os.path.exists(f): return
    X = np.load(f"{F}/{ds}_train.npy"); y, _ = lab(ds); K = y.max() + 1; out = np.zeros((len(y), K), np.float32)
    for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); out[hold] = stable_probs(X[hold], X[fit], y[fit], g, K)
    np.save(f, out); print("oof", ds, g, f"{time.time() - t:.0f}s", flush=True)
def rn(p): return p / p.sum(1, keepdims=True)
def cen_oof(ds):
    f = f"{W}/{ds}_cen_oof.npy"
    if not os.path.exists(f):
        X = np.load(f"{F}/{ds}_train.npy").astype(np.float32); y, _ = lab(ds); K = y.max() + 1; cp = np.empty(len(y), int)
        for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); cp[hold] = S.centroid_pred(X[fit], y[fit], X[hold], K)
        np.save(f, cp)
    return np.load(f)
def ctx(ds, kern, g):
    y, yv = lab(ds); K = int(y.max()) + 1; Nc = np.bincount(y, minlength=K).astype(float); p, v, o = (np.load(f"{W}/{ds}_g{g}_{w}.npy").astype(np.float64) for w in ("tr", "va", "oof"))
    if kern == "mean":
        Nt = np.repeat(Nc[None], len(y), 0); Nt[np.arange(len(y)), y] -= 1; p = p / Nt; v = v / Nc
        for hold in folds(y): o[hold] /= np.bincount(np.delete(y, hold), minlength=K)
    p, v, o = rn(p), rn(v), rn(o); par, Kc, _ = cmap(ds); h = p.argmax(1); q = p.copy(); q[np.arange(len(p)), h] = 0; r = q.sum(1, keepdims=True); zr = int((r <= 0).sum()); cv = np.bincount(yv, minlength=K); leaf = v.argmax(1)
    if zr: raise FloatingPointError(f"{zr} zero-residual rows")
    n = np.bincount(h, minlength=K).astype(float); mac = lambda a, b, c: float(np.mean([(a[b == k] == k).mean() for k in range(K) if c[k]]))
    inf = dict(N=len(y), A=int((n > 0).sum()), K=K, loo_micro=float((h == y).mean()), loo_macro=mac(h, y, Nc), val_micro=float((leaf == yv).mean()), val_macro=mac(leaf, yv, cv), empty_pct=float(100 * (n == 0).mean()), min_residual=float(r.min()), oof_micro=float((o.argmax(1) == y).mean()), empty_classes=[int(i) for i in np.flatnonzero(n == 0)])
    return dict(p=p, q=q / r, h=h, o=o.argmax(1), c=cen_oof(ds), y=y, yv=yv, leaf=leaf, par=par, Kc=Kc, K=K, n=n, inf=inf, cen=S.sim_labels(S.cen_sim(np.load(f"{F}/{ds}_train.npy").astype(np.float32), y, K)))
def trees(c, w=None):
    """All trees for query weights w (None = ones). Failures are returned as strings."""
    K, h, N = c["K"], c["h"], len(c["h"]); w1 = np.ones(N) if w is None else w; M = csr_matrix((w1, (h, np.arange(N))), shape=(K, N)); Q = np.asarray(M @ c["q"]); n = np.bincount(h, weights=w1, minlength=K); pi = (c["p"] * w1[:, None]).sum(0) / w1.sum(); Qm = q_from(Q, n); L2 = np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pi[None] + EPS)), 0)); cf = lambda z: np.bincount(c["y"] * K + z, weights=w1, minlength=K * K).reshape(K, K); T = {}
    def put(m, f):
        try: T[m] = f()
        except Exception as e: T[m] = f"{type(e).__name__}: {e}"
    act2 = (n > 0).sum() >= 2
    def need(f): 
        if not act2: raise FloatingPointError("|A|<2")
        return f()
    for m, (nl, no) in dict(DCH2=("QI-micro", "row-L2"), QImacro_rowL2=("QI-macro", "row-L2"), GlobalPrior_rowmax=("eq8", "row-max"), QImicro_rowmax=("QI-micro", "row-max")).items(): put(m, lambda: need(lambda: dch2_labels(Q, n, pi, nl, no)[0]))
    put("GlobalPrior_rowmax_plain", lambda: need(lambda: tree_labels(normalise(residual(Q, n, pi, "eq8")[0], "row-max")))); put("Raw", lambda: tree_labels(Qm)); put("LogLift", lambda: tree_labels(L2)); put("Raw_C", lambda: need(lambda: active_tree_labels(Qm, n, Q=Qm)[0])); put("LogLift_C", lambda: need(lambda: active_tree_labels(L2, n, Q=Qm)[0])); T["CentroidLinkage"] = c["cen"]; Ch = cf(h); put("ConfSim_avg", lambda: S.conf_labels(Ch, "average")); put("ConfSim_complete", lambda: S.conf_labels(Ch, "complete")); put("ConfCache_OOF", lambda: S.conf_labels(cf(c["o"]))); put("ConfCentroid_OOF", lambda: S.conf_labels(cf(c["c"]))); return T, n, dict(Q=Q, n=n, pi=pi, Qm=Qm)
def induced(L, sc, Kc):
    """Partition of scored classes where the restricted tree has exactly Kc groups; otherwise the PCFH_torch tie rule; if the tree is too coarse, its finest level."""
    prev = None
    for k in sorted(L, reverse=True):
        l = np.unique(L[k][sc], return_inverse=True)[1]; u = l.max() + 1
        if u == Kc: return l
        if u < Kc:
            if prev is None: return l
            groups = [tuple(np.flatnonzero(prev == i)) for i in range(prev.max() + 1)]; parents = sorted(tuple(np.flatnonzero(l == i)) for i in range(u)); groups.sort()
            while len(groups) > Kc:
                cand = []
                for P in parents:
                    ch = [G for G in groups if set(G) <= set(P)]
                    if len(ch) >= 2: cand.append((P, ch[0], ch[1]))
                _, a, b = min(cand); groups = sorted([G for G in groups if G not in (a, b)] + [tuple(sorted(a + b))])
            o = np.empty(len(sc), int)
            for i, G in enumerate(groups): o[list(G)] = i
            return o
        prev = l
    return prev
def dp_scored(L, act, par):
    la = np.flatnonzero(act & (par >= 0)); ta = par[la]; m = len(la); done = np.eye(m, dtype=bool); iu = np.triu(np.ones((m, m), bool), 1); same = (ta[:, None] == ta[None]) & iu; s = 0.0; prev = None
    if not same.any(): return float("nan")
    for k in sorted(L, reverse=True):
        l = np.unique(L[k][la], return_inverse=True)[1]
        if prev is not None and np.array_equal(l, prev): continue
        prev = l; new = (l[:, None] == l[None]) & ~done; a, b = np.nonzero(new & same)
        if len(a): g = np.zeros((l.max() + 1, ta.max() + 1)); np.add.at(g, (l, ta), 1); s += (g[l[a], ta[a]] / g.sum(1)[l[a]]).sum()
        done |= new
    return float(s / same.sum())
def score(L, c, act, full=True):
    par, Kc, yv, leaf = c["par"], c["Kc"], c["yv"], c["leaf"]; sc = np.flatnonzero(par >= 0); l = induced(L, sc, Kc); pos = np.full(c["K"], -1); pos[sc] = np.arange(len(sc)); m = (par[yv] >= 0) & (pos[leaf] >= 0); d = dict(cls=float(nmi(par[sc], l)), smp=float(nmi(par[yv[m]], l[pos[leaf[m]]])), dpA=dp_scored(L, act, par))
    if full: f = labels_at(L, Kc)[0][sc]; d.update(K_eff=int(l.max() + 1), cls_ari=float(ari(par[sc], l)), smp_cov=float(m.mean()), cls_fullcut=float(nmi(par[sc], f)), K_eff_fullcut=int(len(np.unique(f))), sizes=sorted(np.bincount(l).tolist(), reverse=True), part=l.tolist())
    return d
def point(a):
    ds, kern, g = a; t = time.time()
    try: c = ctx(ds, kern, g)
    except FloatingPointError as e: print(a, "UNDEFINED", e, flush=True); return dict(ds=ds, kernel=kern, gamma=g, undefined=str(e))
    T, n, st = trees(c); act = n > 0; rows = {m: (dict(undefined=L) if isinstance(L, str) else score(L, c, act)) for m, L in T.items()}; out = dict(ds=ds, kernel=kern, gamma=g, rows=rows, **c["inf"])
    if "part" in rows["DCH2"]:
        l = np.array(rows["DCH2"]["part"]); t0 = c["par"][c["par"] >= 0]; rng = np.random.default_rng(0); z = np.array([nmi(t0, rng.permutation(l)) for _ in range(1000)]); out["chance_cls"] = [float(z.mean()), float(np.percentile(z, 95))]; out["ipf"] = {k: v for k, v in residual(st["Q"], st["n"], st["pi"], "QI-micro")[1].items()}
    print(ds, kern, g, "A", out["A"], {m: (r["undefined"][:30] if "undefined" in r else (round(r["cls"], 3), round(r["smp"], 3), round(r["dpA"], 3), r["K_eff"])) for m, r in rows.items()}, f"{time.time() - t:.0f}s", flush=True); return out
_C = {}
def boot(a):
    ds, kern, g, rng = a; key = (ds, kern, g)
    if key not in _C: _C.clear(); _C[key] = ctx(ds, kern, g)
    c = _C[key]; N = len(c["h"]); res = []
    for s in rng:
        w = np.random.default_rng([7, s]).multinomial(N, np.full(N, 1 / N)).astype(float); T, n, _ = trees(c, w); row = {}
        for m, L in T.items():
            if isinstance(L, str): row[m] = None
            else: d = score(L, c, n > 0, False); row[m] = [d["cls"], d["smp"], d["dpA"]]
        res.append(row)
    return f"{ds}|{kern}|{g}", rng.start, res
def cases(g, ds="shapenet55"):
    c = ctx(ds, "sum", g); par, _, m = cmap(ds); nm = [x["name"] for x in m["classes"]]; grp = [x["group"] for x in m["classes"]]; T, n, st = trees(c); R, _ = residual(st["Q"], n, st["pi"], "QI-micro"); Rh = normalise(R, "row-L2"); act = np.flatnonzero(n > 0); A = len(act); Ra = Rh[np.ix_(act, act)]; Sm = 0.5 * (Ra + Ra.T); np.fill_diagonal(Sm, 1.0); off = ~np.eye(A, dtype=bool); hi = Sm[off].max(); Sm = Sm / hi; np.fill_diagonal(Sm, 1.0); d = np.maximum(1 - Sm, 0); np.fill_diagonal(d, 0); Z = linkage(squareform(d, checks=False), method="average")
    for k in range(A, 1, -1): assert np.array_equal(fcluster(Z, t=k, criterion="maxclust") - 1, T["DCH2"][k][act])
    X = np.load(f"{F}/{ds}_train.npy").astype(np.float32); cs = S.cen_sim(X, c["y"], c["K"]); C = S.conf(c["y"], c["h"], c["K"]); Nc = np.bincount(c["y"], minlength=c["K"]); off_cs = cs[~np.eye(c["K"], dtype=bool)]; node = {i: [i] for i in range(A)}; out = []
    for r, (a, b, ht, _) in enumerate(Z):
        l, rr = node[int(a)], node[int(b)]; sub = Sm[np.ix_(l, rr)]; i, j = np.unravel_index(sub.argmax(), sub.shape); i, j = int(act[l[i]]), int(act[rr[j]]); node[A + r] = l + rr; nn = lambda i: int(np.where(np.arange(c["K"]) == i, -9, cs[i]).argmax())
        out.append(dict(rank=r + 1, height=float(ht), left=[nm[act[x]] for x in l], right=[nm[act[x]] for x in rr], leaf_leaf=len(l) == 1 and len(rr) == 1, pair=[nm[i], nm[j]], groups=[grp[i], grp[j]], cross=bool(par[i] >= 0 and par[j] >= 0 and par[i] != par[j]), sym_score=float(sub.max()), S_ij=float(Rh[i, j]), S_ji=float(Rh[j, i]), Q_ij=float(st["Qm"][i, j]), Q_ji=float(st["Qm"][j, i]), pi=[float(st["pi"][i]), float(st["pi"][j])], loo_conf=[int(C[i, j]), int(C[j, i])], N=[int(Nc[i]), int(Nc[j])], routed=[int(n[i]), int(n[j])], centroid_cos=float(cs[i, j]), centroid_nn=[nm[nn(i)], nm[nn(j)]], centroid_cos_pct=float(100 * (off_cs < cs[i, j]).mean())))
    _, info = dch2_labels(st["Q"], n, st["pi"]); emp = np.flatnonzero(n == 0); return dict(gamma=g, A=A, empties={nm[e]: nm[h] for e, h in zip(emp, info["host"])}, listA=[x for x in out if x["cross"]][:5], listB=out[:5], merges=out)
if __name__ == "__main__":
    w = sys.argv[1]; P = [(ds, k, g) for ds in DS for k in ("sum", "mean") for g in GS]
    if w == "oof":
        with Pool(4) as p: p.map(oof_job, [(d, g) for d in DS for g in GS], chunksize=1)
        [cen_oof(d) for d in DS]; print("OOF_DONE")
    if w == "points":
        with Pool(8) as p: R = p.map(point, P, chunksize=1)
        json.dump(R, open(OUT + "/points.json", "w"), indent=1); print("POINTS_DONE", len(R))
    if w == "boot":
        nb = int(os.environ.get("NB", 1000)); J = [(d, k, g, range(i, min(i + 100, nb))) for d in DS for k, g in BOOT for i in range(0, nb, 100)]
        with Pool(12) as p: R = p.map(boot, J, chunksize=1)
        o = {}
        for k, s, r in sorted(R, key=lambda x: (x[0], x[1])): o.setdefault(k, []).extend(r)
        json.dump(o, open(OUT + "/boot.json", "w")); sm = {}
        for k, rows in o.items():
            sm[k] = {}
            for b in rows[0]:
                if b == "DCH2": continue
                for j, mt in enumerate(("cls", "smp", "dpA")):
                    x = np.array([r["DCH2"][j] - r[b][j] for r in rows if r["DCH2"] and r[b]]); x = x[np.isfinite(x)]; sm[k][f"{b}|{mt}"] = [float(x.mean()), float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)), len(x)] if len(x) else None
        json.dump(sm, open(OUT + "/boot_summary.json", "w"), indent=1); print("BOOT_DONE", {k: len(v) for k, v in o.items()})
    if w == "cases": json.dump([cases(g) for g in (2000, 5000)], open(OUT + "/cases.json", "w"), indent=1); print("CASES_DONE")
