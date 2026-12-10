"""F13 (review response 2026-12-11): simplest fixed variant, class-mean kernel + Global-Prior (row-l2, active UPGMA),
on all 14 benchmarks. Post-freeze; the frozen default is unchanged.
12 sets: class-mean LOO cache recomputed with the gammas stored in F12/<name>.json (same call as the F6 branch of
f12_sets.py). Gate: QI-micro on that P equals the stored "F6 DCH forced mean" Class-NMI.
ImageNet-1K / iNaturalist21: from the f_stream.py fused_mean statistics (as f_big.py). Gate: QI-micro equals stored F6.
Usage: python f13_minimal.py GPU name[,name...]   (names as in F12/ or imnet, inat)
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np
from common import *
from trees import *
from dch_v3 import all_centroid_trees, eval_refs
from dch_v3.core import run_dch_from_P, cache_probs_gpu, fuse_probs
set_precision()
OUT = f"{W}/final_round/F13"; os.makedirs(OUT, exist_ok=True)
NEW = "F13 class-mean + Global-Prior"


def small(name, gpu):
    from f12_sets import load
    dev = f"cuda:{gpu}"; t0 = time.time()
    old = json.load(open(f"{W}/final_round/F12/{name}.json"))
    Xs, y, K, refs, pkeys = load(name); y = np.asarray(y, np.int64)
    ct, creps = all_centroid_trees(Xs, y, K)
    P = fuse_probs([cache_probs_gpu(X, X, y, g, K, kernel="mean", loo=True, device=dev) for X, g in zip(Xs, old["gammas"])])
    T = {"F6 DCH forced mean (recomputed)": run_dch_from_P(P, K, centroids_bb_plain=creps["bb_plain"])[0],
         NEW: run_dch_from_P(P, K, null="Global-Prior", scaling="row-L2", centroids_bb_plain=creps["bb_plain"])[0]}
    return finish(name, T, refs, pkeys, old["class_nmi_primary"], t0)


def big(ds, gpu):
    t0 = time.time()
    SR = f"{W}/final_round/stream/{ds}"; BBS = ("dinov2", "clipvitL14")
    if ds == "imnet":
        K = 1000; y = imnet_labels()[0]; refs, k6, pkeys = imnet_refs(); nsh = 8; name = "imagenet"
    else:
        K = 1103; y = np.load(f"{W2}/inat_yt.npy").astype(np.int64); nsh = 6; name = "inat21"
        refs = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False) for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}; pkeys = ["order", "class", "phylum"]
    st = {}
    for s in range(nsh):
        z = np.load(f"{SR}/stats_{s}of{nsh}.npz")
        for k in z.files:
            if k.startswith(("Q_", "n_", "pi_")):
                st[k] = st.get(k, 0) + z[k]
    Xs = [np.load(f"{D}/representations/{bb}/{name}_train.npy", mmap_mode="r") for bb in BBS]
    ct, creps = all_centroid_trees(Xs, y, K); bbp = creps["bb_plain"]
    tr = lambda null: dch_from_stats(st["Q_fused_mean"], st["n_fused_mean"], st["pi_fused_mean"], null=null, scaling="row-L2", bb_plain=bbp)["L"]
    T = {"F6 DCH forced mean (recomputed)": tr("QI-micro"), NEW: tr("Global-Prior")}
    old = json.load(open(f"{W}/final_round/FBIG/{ds}.json"))["class_nmi_primary"]
    return finish(ds, T, refs, pkeys, old, t0)


def finish(name, T, refs, pkeys, old, t0):
    rec = dict(name=name, class_nmi_primary={m: float(eval_refs(L, refs, pkeys)["primary"]) for m, L in T.items()})
    g = rec["class_nmi_primary"]["F6 DCH forced mean (recomputed)"]
    rec["gate_forced_mean"] = dict(stored=old["F6 DCH forced mean"], now=g, ok=abs(old["F6 DCH forced mean"] - g) < 5e-4)
    rec["seconds"] = time.time() - t0; rec["frozen_check_end"] = frozen_check()["ok"]
    json.dump(rec, open(f"{OUT}/{name}.json", "w"), indent=1, default=float)
    print("DONE", name, json.dumps(rec["class_nmi_primary"]), rec["gate_forced_mean"], round(rec["seconds"]), flush=True)


if __name__ == "__main__":
    assert frozen_check()["ok"]
    gpu = int(sys.argv[1])
    for nm in sys.argv[2].split(","):
        (big if nm in ("imnet", "inat") else small)(nm, gpu)
