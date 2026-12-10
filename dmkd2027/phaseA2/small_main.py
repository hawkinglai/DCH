"""CIFAR-100 / CUB-200 unified tables (arithmetic NMI, class & sample, ARI, DP on common A, plain full-K DP) + bootstrap B=1000 (CIFAR, gamma 5, fused)."""
import sys, os, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from dch2.frozen import *
from dch2.core import nmi, linkage, fcluster, squareform
from sklearn.metrics import adjusted_rand_score as ari
from scipy.sparse import csr_matrix
from scipy.optimize import linear_sum_assignment
from multiprocessing import Pool
W = H + "/work/small"; D = os.environ["DCH_DATA"]; TC = D + "/task_checkpoints/2space/clipvitL14_dinov2"; EPS = 1e-12
CFG = {"cifar": ("cifar100", 100, 20), "cub": ("cub", 200, 37)}; GS = {"cifar": (5, 21), "cub": (5, 75)}
def lab(ds, s): return np.load(f"{D}/labels/{CFG[ds][0]}_{s}.npy").astype(int)
def parents(ds): return np.load(os.environ["DCH_WORK"] + "/smoke_02b/work/" + ("cifar_par.npy" if ds == "cifar" else "cub_par.npy"))
def prob(ds, rep, g, what):
    if rep == "fused": a, b = (np.load(f"{W}/{ds}_{r}_g{g}_{what}.npy").astype(np.float64) for r in ("dinov2", "clipvitL14")); return fuse(a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True))
    p = np.load(f"{W}/{ds}_{rep}_g{g}_{what}.npy").astype(np.float64); return p / p.sum(1, keepdims=True)
def suff(P, K):
    h = P.argmax(1); i = np.arange(len(P)); q = P.copy(); q[i, h] = 0; r = q.sum(1, keepdims=True)
    if np.any(r <= 0): raise FloatingPointError("zero residual")
    q /= r; M = csr_matrix((np.ones(len(P)), (h, i)), shape=(K, len(P))); return np.asarray(M @ q), np.bincount(h, minlength=K).astype(float), P.mean(0), h, q
def z_labels(Z, K): return {k: fcluster(Z, k, "maxclust") - 1 for k in range(K, 1, -1)}
def sim_labels(S, method="average"):
    K = len(S); sim = 0.5 * (S + S.T); np.fill_diagonal(sim, 1.0); off = ~np.eye(K, dtype=bool); hi = sim[off].max()
    if hi > 1e-12: sim = sim / hi; np.fill_diagonal(sim, 1.0)
    d = np.maximum(1 - sim, 0); np.fill_diagonal(d, 0); return z_labels(linkage(squareform(d, checks=False), method=method), K)
def conf_labels(C, method="average"): r = C.sum(1, keepdims=True).astype(float); r[r == 0] = 1; Pc = C / r; S = Pc + Pc.T; np.fill_diagonal(S, 0); return sim_labels(S, method)
def conf(y, p, K): C = np.zeros((K, K)); np.add.at(C, (y, p), 1.0); return C
def cen_sim(X, y, K): X = X / np.linalg.norm(X, axis=1, keepdims=True); c = np.zeros((K, X.shape[1])); np.add.at(c, y, X); c /= np.maximum(np.bincount(y, minlength=K)[:, None], 1); c /= np.linalg.norm(c, axis=1, keepdims=True); return c @ c.T
def feats(ds, rep, s): return np.load(f"{D}/representations/{rep}/{CFG[ds][0]}_{s}.npy").astype(np.float32)
def concat(ds, rep, s):
    if rep == "fused": return np.concatenate([feats(ds, r, s) / np.linalg.norm(feats(ds, r, s), axis=1, keepdims=True) for r in ("dinov2", "clipvitL14")], 1)
    return feats(ds, rep, s)
def centroid_pred(X, y, Xq, K): X = X / np.linalg.norm(X, axis=1, keepdims=True); c = np.zeros((K, X.shape[1])); np.add.at(c, y, X); c /= np.maximum(np.bincount(y, minlength=K)[:, None], 1); c /= np.linalg.norm(c, axis=1, keepdims=True); Xq = Xq / np.linalg.norm(Xq, axis=1, keepdims=True); return (Xq @ c.T).argmax(1)
def cache_l2h(P, log):
    k = P.shape[1]; leaf = P.argmax(1); cf = P.max(1); cf = np.log(np.maximum(cf, EPS)) if log else cf; sc = np.array([cf[leaf == c].mean() if (leaf == c).any() else np.inf for c in range(k)]); rows = [np.flatnonzero(leaf == c) for c in range(k)]; groups = [(i,) for i in range(k)]; snaps = {k: groups[:]}
    while len(groups) > 1:
        src = min(groups, key=lambda g: (float(np.mean(sc[list(g)])), g)); rr = np.concatenate([rows[c] for c in src]); mass = np.zeros(k); bl = P[rr].copy(); bl[:, list(src)] = 0; bl /= np.maximum(bl.sum(1, keepdims=True), EPS); dl = bl.argmax(1); np.add.at(mass, dl, bl[np.arange(len(bl)), dl])
        dst = max((g for g in groups if g != src), key=lambda g: (float(np.mean(mass[list(g)])), tuple(-v for v in g))); groups = [g for g in groups if g not in (src, dst)]; groups.append(tuple(sorted(src + dst))); groups.sort(); snaps[len(groups)] = [tuple(g) for g in groups]
    L = {}
    for kk, gs in snaps.items():
        if kk > 1:
            v = np.empty(k, int)
            for i, g in enumerate(gs): v[list(g)] = i
            L[kk] = v
    return L
# raw features, heads averaged (fixed 2026-12-01; L2H rows in small_main.json predate this, use small_main_v2.json)
def l2h_turtle(ds, seed, device="cpu"):
    K = CFG[ds][1]; c = torch.load(f"{TC}/{CFG[ds][0] if ds == 'cifar' else 'cub'}/turtle_clipvitL14_dinov2_innerlr0.001_outerlr0.001_T6000_M10_coldstart_gamma10.0_bs10000_seed{seed}.pt", map_location="cpu", weights_only=False); w1, b1, w2, b2 = c["phi1"]["weight"].float(), c["phi1"]["bias"].float(), c["phi2"]["weight"].float(), c["phi2"]["bias"].float(); l2 = lambda x: torch.from_numpy(x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), EPS)).float()
    f_ = lambda x: torch.from_numpy(np.asarray(x, np.float32)); lg = 0.5 * (f_(feats(ds, "clipvitL14", "train")) @ w1.T + b1 + f_(feats(ds, "dinov2", "train")) @ w2.T + b2); lg = lg.numpy(); yt = lab(ds, "train"); pred = lg.argmax(1); C = np.zeros((K, K), int); np.add.at(C, (pred, yt), 1); cl, kls = linear_sum_assignment(-C); m = np.empty(K, int); m[kls] = cl; lg = lg[:, m]; return lg
def l2h_steps(logits):
    k = logits.shape[1]; groups = [frozenset([i]) for i in range(k)]; pr = np.exp(logits - logits.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); asg, cf = pr.argmax(1), pr.max(1); sc = np.array([cf[asg == c].mean() if (asg == c).any() else np.inf for c in range(k)]); rows = [np.flatnonzero(asg == c) for c in range(k)]; st = []
    for _ in range(k - 1):
        src = min(groups, key=lambda g: (float(np.sum(sc[list(g)])), tuple(sorted(g)))); r = np.concatenate([rows[c] for c in src]); bl = logits[r].copy(); bl[:, list(src)] = -np.inf; p = np.exp(bl - bl.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); d = p.argmax(1); mass = np.zeros(k); np.add.at(mass, d, p[np.arange(len(p)), d])
        dst = max((g for g in groups if g != src), key=lambda g: (float(np.mean(mass[list(g)])), tuple(-v for v in sorted(g)))); st.append((src, dst)); groups = [g for g in groups if g not in (src, dst)] + [src | dst]
    return st
def steps_labels(st, K):
    groups = [frozenset([i]) for i in range(K)]; L = {K: np.arange(K)}
    for s, d in st:
        groups = [g for g in groups if g not in (s, d)] + [s | d]; v = np.empty(K, int)
        for i, g in enumerate(groups): v[list(g)] = i
        if len(groups) > 1: L[len(groups)] = v
    return L
def score(L, act, par, Kc, leaf, yv, K):
    lab_, eff = labels_at(L, Kc); d = dict(cls_nmi=float(nmi(par, lab_)), smp_nmi=float(nmi(par[yv], lab_[leaf])), cls_ari=float(ari(par, lab_)), smp_ari=float(ari(par[yv], lab_[leaf])), dpA=float(dp_on_A(L, act, par)), K_eff=int(len(np.unique(lab_))))
    LL = {k: v for k, v in L.items()}; d["dp_fullK"] = float(__import__("dch2.core", fromlist=["dp_fast"]).dp_fast(LL, par)); return d
def method_trees(ds, rep, g):
    K, Kc = CFG[ds][1:]; y, yv = lab(ds, "train"), lab(ds, "val"); P, V = prob(ds, rep, g, "tr"), prob(ds, rep, g, "va"); Q, n, pi, h, _ = suff(P, K); act = n > 0; leaf = V.argmax(1); Qm = q_from(Q, n); T = {}
    for nm, (nl, no) in dict(DCH2=("QI-micro", "row-L2"), QImacro_rowL2=("QI-macro", "row-L2"), QImicro_rowmax=("QI-micro", "row-max"), QImicro_debias=("QI-micro", "debias-only"), masked_rowmax=("masked", "row-max"), eq8_rowmax=("eq8", "row-max")).items(): T[nm] = dch2_labels(Q, n, pi, nl, no)[0]
    R, _ = residual(Q, n, pi, "eq8"); T["old_DCH_plain"] = tree_labels(normalise(R, "row-max")); T["DCH2_plain"] = tree_labels(normalise(residual(Q, n, pi, "QI-micro")[0], "row-L2")); T["Raw"] = tree_labels(Qm); ll = np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pi[None] + EPS)), 0)); T["LogLift"] = tree_labels(ll); T["CentroidLinkage"] = sim_labels(cen_sim(concat(ds, rep, "train"), y, K)); C = conf(y, h, K); T["ConfSim_avg"] = conf_labels(C, "average"); T["ConfSim_complete"] = conf_labels(C, "complete")
    o = prob(ds, rep, g, "oof").argmax(1); T["ConfCache_OOF"] = conf_labels(conf(y, o, K))
    from pcfh_split import folds
    Xt = concat(ds, rep, "train"); cp = np.empty(len(y), int)
    for hold in folds(y): fit = np.setdiff1d(np.arange(len(y)), hold); cp[hold] = centroid_pred(Xt[fit], y[fit], Xt[hold], K)
    T["ConfCentroid_OOF"] = conf_labels(conf(y, cp, K)); T["CacheL2H_P"] = cache_l2h(P, False); T["CacheL2H_logP"] = cache_l2h(P, True)
    return T, dict(Q=Q, n=n, pi=pi, act=act, leaf=leaf, P=P, h=h, y=y, yv=yv, oof=o, flat=float((leaf == yv).mean()))
def run(a):
    ds, rep, g = a; K, Kc = CFG[ds][1:]; par = parents(ds); T, c = method_trees(ds, rep, g); out = dict(ds=ds, rep=rep, g=g, A=int(c["act"].sum()), K=K, coverage=float(c["act"].mean()), flat_val=c["flat"], rows={})
    for nm, L in T.items(): out["rows"][nm] = score(L, c["act"], par, Kc, c["leaf"], c["yv"], K)
    if rep == "fused": 
        for sd in ((0, 1, 2, 3, 42) if ds == "cifar" else (0, 1, 2, 3, 4)):
            st = l2h_steps(l2h_turtle(ds, sd)); out["rows"][f"L2H_TURTLE_s{sd}"] = score(steps_labels(st, K), c["act"], par, Kc, c["leaf"], c["yv"], K)
    print(ds, rep, g, "A", out["A"], "flat", round(c["flat"], 4), {m: (round(v["cls_nmi"], 3), round(v["smp_nmi"], 3), round(v["dpA"], 3)) for m, v in out["rows"].items() if m in ("DCH2", "old_DCH_plain", "Raw", "CentroidLinkage", "ConfSim_avg")}, flush=True); return out
def boot(seed_range):
    ds, g = "cifar", 5; K, Kc = CFG[ds][1:]; par = parents(ds); T, c = method_trees(ds, "fused", g); P, y, h, o = c["P"], c["y"], c["h"], c["oof"]; q = P.copy(); q[np.arange(len(P)), h] = 0; q /= q.sum(1, keepdims=True); N = len(P); res = []
    for s in seed_range:
        w = np.random.default_rng([7, s]).multinomial(N, np.full(N, 1 / N)).astype(float); nz = w > 0; M = csr_matrix((w[nz], (h[nz], np.flatnonzero(nz))), shape=(K, N)); Qb = np.asarray(M @ q); nb = np.bincount(h, weights=w, minlength=K); pb = (P * w[:, None]).sum(0) / N; act = nb > 0; mv = lambda L: (float(nmi(par, labels_at(L, Kc)[0])), float(nmi(par[c["yv"]], labels_at(L, Kc)[0][c["leaf"]])), float(dp_on_A(L, act, par))); Qm = q_from(Qb, nb); row = {}
        row["DCH2"] = mv(dch2_labels(Qb, nb, pb)[0]); row["Raw"] = mv(tree_labels(Qm)); row["LogLift"] = mv(tree_labels(np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + EPS) / (pb[None] + EPS)), 0)))); Cw = np.bincount(y * K + h, weights=w, minlength=K * K).reshape(K, K); row["ConfSim_avg"] = mv(conf_labels(Cw)); row["ConfCache_OOF"] = mv(conf_labels(np.bincount(y * K + o, weights=w, minlength=K * K).reshape(K, K))); res.append(row)
    return res
if __name__ == "__main__":
    sys.path.insert(0, os.environ["DCH_PCFH"] + "/src")
    J = [(ds, r, g) for ds in ("cifar", "cub") for r in ("fused", "dinov2", "clipvitL14") for g in GS[ds]]
    with Pool(8) as p: out = p.map(run, J, chunksize=1)
    json.dump(out, open(H + "/small_main.json", "w"), indent=1); print("SMALL_MAIN_DONE", flush=True)
    with Pool(24) as p: R = p.map(boot, [range(i, i + 42) for i in range(0, 1000, 42)], chunksize=1)
    R = [x for c in R for x in c][:1000]; json.dump(R, open(H + "/cifar_boot.json", "w")); print("BOOT_DONE", len(R))
