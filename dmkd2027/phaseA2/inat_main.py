"""iNat21 mpf300 (5 seeds) and full: unified baselines, Section 5 rows. CPU; caches read-only. Not run: 5-fold OOF Confusion-Cache for mpf300/full (needs new kernel runs)."""
import sys, os, json, time, numpy as np; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.append(os.environ["DCH_WORK"] + "/smoke_02b")
from dch2.frozen import *
from dch2.core import nmi, linkage, fcluster, squareform
import stats as st
from multiprocessing import Pool
import small_main as S
K = 1103; W2 = st.W; LV = {"order": 273, "class": 51, "phylum": 13}; SEEDS = (0, 1, 2, 3, 42); OUT = H + "/work/inat"; os.makedirs(OUT, exist_ok=True); D = st.D
def par(l): return np.load(f"{W2}/inat_par_{l}.npy")
YT, YV = None, None
def per_query(reg, seed, g, kind):
    """hard argmax (fused robust) and Q, n, pi for the point; optional oracle source or class-mean kernel."""
    global YT, YV
    YT = np.load(W2 + "/inat_yt.npy"); YV = np.load(W2 + "/inat_yv.npy"); idx = np.arange(len(YT)) if reg == "full" else np.load(f"{W2}/inat_idx_mpf300_{seed}.npy"); y = YT[idx]; a = np.load(st.inat_paths(reg, seed, g, "train", "dino"), mmap_mode="r"); b = np.load(st.inat_paths(reg, seed, g, "train", "clip"), mmap_mode="r"); Nc = np.bincount(y, minlength=K).astype(float); Q = np.zeros((K, K)); n = np.zeros(K); pi = np.zeros(K); hh = np.empty(len(y), np.int16); ent = 0
    for s in range(0, len(y), 8192):
        pa, pb = S_rn(np.asarray(a[s:s + 8192], np.float64)), S_rn(np.asarray(b[s:s + 8192], np.float64)); ys = y[s:s + 8192]
        if kind == "mean":
            Nt = np.repeat(Nc[None], len(ys), 0); Nt[np.arange(len(ys)), ys] -= 1; f = lambda m: S_rn(np.divide(m, Nt, out=np.zeros_like(m), where=Nt > 0)); p = 0.5 * (f(pa) + f(pb))
        else: p = 0.5 * (pa + pb)
        h = ys if kind == "oracle" else p.argmax(1); hh[s:s + len(ys)] = h; i = np.arange(len(ys)); q = p.copy(); q[i, h] = 0; r = q.sum(1, keepdims=True); q /= np.maximum(r, 1e-300)
        if np.any(r <= 0): raise FloatingPointError("zero residual")
        Q += np.asarray(st.csr_matrix((np.ones(len(ys)), (h, i)), shape=(K, len(ys))) @ q); n += np.bincount(h, minlength=K); pi += p.sum(0)
    va = np.load(st.inat_paths(reg, seed, g, "val", "dino"), mmap_mode="r"); vb = np.load(st.inat_paths(reg, seed, g, "val", "clip"), mmap_mode="r"); leaf = []
    for s in range(0, len(YV), 16384):
        x, z = S_rn(np.asarray(va[s:s + 16384], np.float64)), S_rn(np.asarray(vb[s:s + 16384], np.float64)); leaf.append(((S_rn(x / Nc) + S_rn(z / Nc)) if kind == "mean" else (x + z)).argmax(1))
    leaf = np.concatenate(leaf); cnt = np.bincount(YV, minlength=K); ok = leaf == YV; return dict(Q=Q, n=n, pi=pi / len(y), h=hh.astype(int), y=y, leaf=leaf, idx=idx, micro=float(ok.mean()), macro=float(np.mean((np.bincount(YV[ok], minlength=K) / np.maximum(cnt, 1))[cnt > 0])), loo_acc=float((hh == y).mean()))
def S_rn(p): return p / p.sum(1, keepdims=True)
def metrics(L, act, leaf):
    out = {}; 
    for l, kk in LV.items(): lab, eff = labels_at(L, kk); p = par(l); out[l] = dict(cls=float(nmi(p, lab)), smp=float(nmi(p[YV], lab[leaf])), dpA=float(dp_on_A(L, act, p)), K_eff=int(len(np.unique(lab))))
    for m in ("cls", "smp", "dpA"): out[m] = float(np.mean([out[l][m] for l in LV])); 
    return out
def trees(c, base=True):
    Q, n, pi, h, y = c["Q"], c["n"], c["pi"], c["h"], c["y"]; act = n > 0; Qm = q_from(Q, n); T = {}
    T["DCH2"] = dch2_labels(Q, n, pi)[0]; T["DCH2_plain"] = tree_labels(normalise(residual(Q, n, pi, "QI-micro")[0], "row-L2")); T["QImacro_rowL2"] = dch2_labels(Q, n, pi, "QI-macro", "row-L2")[0]; T["QImicro_rowmax"] = dch2_labels(Q, n, pi, "QI-micro", "row-max")[0]; T["QImicro_debias"] = dch2_labels(Q, n, pi, "QI-micro", "debias-only")[0]; T["masked_rowmax"] = dch2_labels(Q, n, pi, "masked", "row-max")[0]; T["eq8_rowmax_plain_old"] = tree_labels(normalise(residual(Q, n, pi, "eq8")[0], "row-max"))
    if base:
        C = S.conf(y, h, K); T["Raw"] = tree_labels(Qm); T["LogLift"] = tree_labels(np.where(np.eye(K, dtype=bool), 0, np.maximum(np.log((Qm + 1e-12) / (pi[None] + 1e-12)), 0))); T["ConfSim_avg"] = S.conf_labels(C, "average"); T["ConfSim_complete"] = S.conf_labels(C, "complete")
    return T, act
def point(a):
    reg, seed, g = a; t = time.time(); c = per_query(reg, seed, g, "sum"); T, act = trees(c); 
    if reg != "full":   # class centroids from features (seed memory)
        Xd = np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")[c["idx"]].astype(np.float32); Xc = np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")[c["idx"]].astype(np.float32); X = np.concatenate([Xd / np.linalg.norm(Xd, axis=1, keepdims=True), Xc / np.linalg.norm(Xc, axis=1, keepdims=True)], 1); T["CentroidLinkage"] = S.sim_labels(S.cen_sim(X, c["y"], K))
    r = {nm: metrics(L, act, c["leaf"]) for nm, L in T.items()}; out = dict(reg=reg, seed=seed, g=g, A=int(act.sum()), K=K, coverage=float(act.mean()), val_micro=c["micro"], val_macro=c["macro"], loo=c["loo_acc"], rows=r); print(reg, seed, g, f"{time.time() - t:.0f}s", flush=True); return out
def sec5():
    t = time.time(); o = {}
    for tag, args in {"sum_g5": ("full", 0, 5, "sum"), "oracle_g5": ("full", 0, 5, "oracle"), "mean_g5": ("full", 0, 5, "mean"), "mean_g50": ("full", 0, 50, "mean"), "sum_g50": ("full", 0, 50, "sum")}.items():
        c = per_query(*args); act = c["n"] > 0; T = {"C": dch2_labels(c["Q"], c["n"], c["pi"])[0]}
        if tag in ("sum_g5", "sum_g50"): T["plain"] = tree_labels(normalise(residual(c["Q"], c["n"], c["pi"], "QI-micro")[0], "row-L2")); T["QImacro"] = dch2_labels(c["Q"], c["n"], c["pi"], "QI-macro", "row-L2")[0]
        o[tag] = dict(A=int(act.sum()), K=K, coverage=float(act.mean()), val_micro=c["micro"], val_macro=c["macro"], rows={k: metrics(L, act, c["leaf"]) for k, L in T.items()}); print(tag, f"{time.time() - t:.0f}s", flush=True)
    json.dump(o, open(H + "/section5.json", "w"), indent=1)
if __name__ == "__main__":
    if sys.argv[1] == "sec5": sec5()
    else:
        J = [("mpf300", s, g) for s in SEEDS for g in (5, 50)]
        with Pool(5) as p: R = p.map(point, J, chunksize=1)
        json.dump(R, open(H + "/inat_main.json", "w"), indent=1); print("INAT_DONE")
