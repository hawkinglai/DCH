"""R5.1 CPU timings measured alone on the host (run after every other job): (c) post-cache tree from the accumulated
sufficient statistics and (d) all 10 centroid trees, three runs each, ImageNet-1K and iNaturalist21.
Usage: python timing_cpu.py
"""
import os, sys, time
import numpy as np
from common import *


def tree_from_stats(Qsum, n, pi_sum, bb_plain):
    """v3_runs/fast8gpu_*_full.py tree_from_stats (frozen DCH: QI-micro, row-l2, average linkage on A, host inheritance)."""
    from dch_v3.core import compute_residual, scale_residual, build_active_tree
    pi = pi_sum / pi_sum.sum()
    R, Q, ipf_info = compute_residual(Qsum, n, pi, null="QI-micro")
    Rh, _ = scale_residual(R, scaling="row-L2", active_mask=(n > 0))
    L, tr = build_active_tree(Rh, n, Q, centroids_bb_plain=bb_plain, linkage_method="average")
    return L, ipf_info, tr


def stats(d, nsh, kern):
    st = {}
    for s in range(nsh):
        z = np.load(f"{WORK}/{d}/shard_{s}of{nsh}.npz")
        for k in (f"Q_{kern}_argmax", f"n_{kern}_argmax", f"pi_{kern}_argmax"):
            st[k] = st.get(k, 0) + z[k]
    return st[f"Q_{kern}_argmax"], st[f"n_{kern}_argmax"], st[f"pi_{kern}_argmax"]


if __name__ == "__main__":
    from dch_v3 import all_centroid_trees
    out = dict(loadavg_at_start=os.getloadavg(), omp_num_threads=os.environ.get("OMP_NUM_THREADS"), hardware=hardware(), runs={})
    yt, _ = imnet_labels()
    yi = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
    for name, prefix, y, K, d, nsh, kern in (("imagenet1k", "imagenet", yt, 1000, "imnet_loo_clean", 8, "sum"),
                                             ("inat21", "inat21", yi, 1103, "inat_loo_clean", 6, "mean")):
        Xs = [np.load(f"{D}/representations/{bb}/{prefix}_train.npy", mmap_mode="r") for bb in ("dinov2", "clipvitL14")]
        cen = []
        for r in range(3):
            t = time.time(); ct, creps = all_centroid_trees(Xs, y, K); cen.append(time.time() - t)
        Q, n, pi = stats(d, nsh, kern)
        post = []
        for r in range(3):
            t = time.time(); L, ipf, tr = tree_from_stats(Q, n, pi, creps["bb_plain"]); post.append(time.time() - t)
        out["runs"][name] = dict(kernel=kern, centroid_all10_seconds=cen, centroid_all10_median=float(np.median(cen)),
                                 post_cache_seconds=post, post_cache_median=float(np.median(post)), ipf=ipf, active=int(tr["A"]), N=int(len(y)), K=K)
        print(name, out["runs"][name]["centroid_all10_median"], out["runs"][name]["post_cache_median"], flush=True)
    out["loadavg_at_end"] = os.getloadavg()
    out["peak_host_rss_gib"] = peak_host_rss_gib()
    dump(out, f"{WORK}/timing_cpu.json")
    print("TIMING_CPU_DONE", flush=True)
