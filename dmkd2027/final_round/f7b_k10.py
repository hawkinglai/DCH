"""F7b: the kappa=10 sum-kernel row of Table 3B for Mean-Prob (same banks rng 700+seed, uniform 50k validation queries).
QI-micro is recomputed as a gate against the stored exp3 values. Usage: python f7b_k10.py GPU"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np
from common import *
from trees import *
from dch_v3 import compute_delta_s, cache_probs_gpu, fuse_probs
from f7_shift import methods, K
set_precision()
dev = f"cuda:{int(sys.argv[1])}"; t0 = time.time(); assert frozen_check()["ok"]
Xd_tr = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r"); Xc_tr = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy"); Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
yt, yv = imnet_labels(); cls_idx = [np.flatnonzero(yt == c) for c in range(K)]; out = []
for seed in range(5):
    rng = np.random.default_rng(700 + seed); perm = rng.permutation(K)
    counts = np.round(500.0 * (10.0 / 500.0) ** (np.arange(K) / (K - 1))).astype(int)
    idx = np.sort(np.concatenate([rng.choice(cls_idx[c], size=min(counts[r], len(cls_idx[c])), replace=False) for r, c in enumerate(perm)]))
    Xdm = np.array(Xd_tr[idx], np.float32, copy=True); Xcm = np.array(Xc_tr[idx], np.float32, copy=True); ym = yt[idx]
    dd = compute_delta_s(Xd_va, Xdm, loo=False, device=dev); dc = compute_delta_s(Xc_va, Xcm, loo=False, device=dev)
    P = fuse_probs([cache_probs_gpu(Xd_va, Xdm, ym, 10.0 / dd, K, kernel="sum", loo=False, device=dev), cache_probs_gpu(Xc_va, Xcm, ym, 10.0 / dc, K, kernel="sum", loo=False, device=dev)])
    r = dict(seed=seed, **methods(P, yv)); out.append(r); print(seed, {m: (round(v["mean5"], 3), v["collapsed_AO"]) for m, v in r.items() if m != "seed"}, flush=True)
json.dump(dict(spec=__doc__, runs=out, seconds=time.time() - t0), open(f"{W}/final_round/F7/F7b_k10.json", "w"), indent=1, default=float); print("DONE", flush=True)
