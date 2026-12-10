"""F5 single encoder and F6 kappa curve on the benchmarks that fit one GPU pass.
F5 (dual-backbone sets except ImageNet-1K and iNaturalist21, which use f_stream.py statistics): for each encoder alone,
  DCH = run_dch_v3([X_l], [X_l], y, K, loo=True) (frozen composite switch decided on that encoder's own P), and the
  single-encoder centroids from all_centroid_trees([X_l], y, K): plain UPGMA, mean-centered UPGMA, mean-centered Ward.
  Reports primary Class-NMI, kernel used, and K=2 Max (larger cluster size at k=2).
F6 kappa in {1,2,3,4,6,8,12,16} on WOS-46985, DBpedia Classes, ShapeNet55, ScanNet200 (switch active at every kappa;
  Delta_s from the kappa=4 run, which does not depend on kappa).
Usage: python f56_sets.py f5 GPU name[,name] | python f56_sets.py f6 GPU name[,name]
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np
from common import *
from trees import *
from f12_sets import load
from dch_v3 import run_dch_v3, all_centroid_trees, eval_refs
set_precision()
OUT = f"{W}/final_round/F56"; os.makedirs(OUT, exist_ok=True)


def k2max(L):
    return int(np.bincount(np.unique(L[2], return_inverse=True)[1]).max())


def f5(name, gpu):
    dev = f"cuda:{gpu}"; t0 = time.time(); Xs, y, K, refs, pkeys = load(name); y = np.asarray(y, np.int64); rec = dict(name=name, K=int(K), encoders={})
    for l, X in enumerate(Xs):
        ct, cr = all_centroid_trees([X], y, K)
        L, P, info = run_dch_v3([X], [X], y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=cr["bb_plain"])
        T = {"DCH": L, "plain UPGMA": ct["bb_plain"], "mean-centered UPGMA": ct["bb_mc"], "mean-centered Ward": ct["bb_mc_ward"]}
        rec["encoders"][str(l)] = dict(kernel=info["kernel_used"], empty_sum_rate=float(info["empty_sum_rate"]), delta=info["deltas"],
                                       cls=dict((m, float(eval_refs(Lm, refs, pkeys)["primary"])) for m, Lm in T.items()), k2max=dict((m, k2max(Lm)) for m, Lm in T.items()))
    rec["seconds"] = time.time() - t0; json.dump(rec, open(f"{OUT}/f5_{name}.json", "w"), indent=1, default=float); print("F5", name, json.dumps(rec["encoders"]), flush=True)


def f6(name, gpu):
    dev = f"cuda:{gpu}"; t0 = time.time(); Xs, y, K, refs, pkeys = load(name); y = np.asarray(y, np.int64)
    ct, cr = all_centroid_trees(Xs, y, K); rec = dict(name=name, K=int(K), curve={}); deltas = None
    for kap in (4, 1, 2, 3, 6, 8, 12, 16):
        L, P, info = run_dch_v3(Xs, Xs, y, K, kappa=float(kap), loo=True, device=dev, centroids_bb_plain=cr["bb_plain"], precomputed_deltas=deltas)
        deltas = info["deltas"]
        rec["curve"][str(kap)] = dict(cls=float(eval_refs(L, refs, pkeys)["primary"]), kernel=info["kernel_used"], empty_sum_rate=float(info["empty_sum_rate"]), k2max=k2max(L))
        print("F6", name, kap, rec["curve"][str(kap)], flush=True)
    c = {float(k): v["cls"] for k, v in rec["curve"].items()}; best = max(v for k, v in c.items() if 2 <= k <= 8)
    rec["plateau"] = dict(best_2_8=best, at4=c[4.0], within_02=bool(best - c[4.0] <= 0.02))
    rec["seconds"] = time.time() - t0; json.dump(rec, open(f"{OUT}/f6_{name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    assert frozen_check()["ok"]
    fn = {"f5": f5, "f6": f6}[sys.argv[1]]; gpu = int(sys.argv[2])
    for nm in sys.argv[3].split(","):
        fn(nm, gpu)
