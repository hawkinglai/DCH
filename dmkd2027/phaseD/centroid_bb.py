"""Amendment 3: equal-weight backbone fusion of class centroids (bb_*) at all fused settings. Post-hoc sensitivity. CPU.
Usage: python centroid_bb.py -> centroid_bb.json"""
import sys, os, json, time; os.environ.setdefault("OMP_NUM_THREADS", "8"); sys.dont_write_bytecode = True
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import seen_all as SA; EH = SA.EH; S = SA.S
from dch2.core import nmi, linkage, fcluster
from multiprocessing import Pool
D = SA.D; W2 = SA.W2; l2 = SA.l2
def means(Xs, y, K, idx=None):
    """Per backbone: class means of row-normalised features and their global mean (streamed)."""
    out = []
    for X in Xs:
        s = None; cnt = np.zeros(K); tot = None; N = len(y)
        for a in range(0, N, 65536):
            rows = np.asarray(X[a:a + 65536] if idx is None else X[np.sort(idx[a:a + 65536])], np.float64); yy = y[a:a + 65536] if idx is None else y[a:a + 65536][np.argsort(idx[a:a + 65536])]
            x = l2(rows)
            if s is None: s = np.zeros((K, x.shape[1])); tot = np.zeros(x.shape[1])
            np.add.at(s, yy, x); cnt += np.bincount(yy, minlength=K); tot += x.sum(0)
        out.append((s / np.maximum(cnt[:, None], 1), tot / N))
    return out
def bb_trees(M, K):
    P = l2(np.concatenate([l2(C) for C, mu in M], 1)); Pc = l2(np.concatenate([l2(C - mu[None]) for C, mu in M], 1)); T = {}
    T["bb_plain"] = S.sim_labels(P @ P.T); T["bb_centred"] = S.sim_labels(Pc @ Pc.T); Z = linkage(P, method="ward"); T["bb_ward"] = {k: fcluster(Z, k, "maxclust") - 1 for k in range(K, 1, -1)}
    Sm = P @ P.T; k = min(10, K - 1); r = np.sort(np.where(np.eye(K, dtype=bool), -9, Sm), 1)[:, -k:].mean(1); T["bb_csls"] = S.sim_labels(2 * Sm - r[:, None] - r[None]); return T
def setting(key):
    t = time.time(); sys.path.insert(0, SA.A2)
    if key == "imagenet":
        import imeval as I; y = np.load(SA.A2 + "/work/imnet_labels.npz")["yt"]; K = 1000; M = means([np.load(f"{D}/representations/{r}/imagenet_train.npy", mmap_mode="r") for r in ("dinov2", "clipvitL14")], y, K); c = dict(cut="imagenet", refs={r: (I.REFS[r][0], I.REFS[r][1], k) for r, k in I.KREF.items()})
    elif key in ("cifar", "cub"):
        K, Kc = S.CFG[key][1:]; y = S.lab(key, "train"); M = means([S.feats(key, r, "train") for r in ("dinov2", "clipvitL14")], y, K); c = dict(cut="full", refs={"coarse": (np.arange(K), S.parents(key), Kc)})
    elif key == "wos":
        sys.path.insert(0, SA.PB); import b2_text_img as B; y, _, par = B.labels("wos"); K = 134; M = means([B.load("wos", cc, "train") for cc in ("bge", "e5")], y, K); c = dict(cut="full", refs={"coarse": (np.arange(K), par, 7)})
    elif key.startswith("inat"):
        _, reg, seed = key.split("_"); K = 1103; yt = np.load(W2 + "/inat_yt.npy"); idx = None if reg == "inatfull" else np.load(f"{W2}/inat_idx_mpf300_{seed}.npy"); y = yt if idx is None else yt[idx]
        M = means([np.load(f"{D}/representations/{r}/inat21_train.npy", mmap_mode="r") for r in ("dinov2", "clipvitL14")], y, K, idx); c = dict(cut="full", refs={l: (np.arange(K), np.load(f"{W2}/inat_par_{l}.npy"), kk) for l, kk in {"order": 273, "class": 51, "phylum": 13}.items()})
    else:
        d = EH.dataset(key); d["name"] = key; y = d["y"]; K = d["K"]; M = means([d["X"][cc][0] for cc in d["reps"]["fused"]], y, K); T = bb_trees(M, K)
        out = {m: {r: EH.score(L, d, np.ones(K, bool), np.zeros(len(d["yv"]), int), full=False)[r]["cls"] for r in d["refs"]} for m, L in T.items()}
        print(key, {m: {r: round(v, 3) for r, v in x.items()} for m, x in out.items()}, f"{time.time() - t:.0f}s", flush=True); return key, dict(cls=out, primary=d["primary"]), None
    T = bb_trees(M, K); out = {}; parts = {}
    for m, L in T.items():
        pp = SA.parts(L, c); out[m] = {r: float(nmi(tr, pr)) for r, (lv, tr, pr) in pp.items()}; parts[m] = {r: (lv.tolist(), tr.tolist(), np.asarray(pr).tolist()) for r, (lv, tr, pr) in pp.items()}
    print(key, {m: {r: round(v, 3) for r, v in x.items()} for m, x in out.items()}, f"{time.time() - t:.0f}s", flush=True); return key, dict(cls=out), parts
if __name__ == "__main__":
    keys = ["cifar", "cub", "wos", "aircraft", "20ng", "imagenet"] + [f"inat_mpf300_{s}" for s in (0, 1, 2, 3, 42)] + ["inat_inatfull_0"]
    with Pool(4) as p: R = p.map(setting, keys, chunksize=1)
    json.dump({k: v for k, v, _ in R}, open(H + "/centroid_bb.json", "w"), indent=1)
    for k, _, pp in R:
        if pp is not None: json.dump(pp, open(f"{SA.W}/bbparts_{k}.json", "w"))
    print("BB_DONE")
