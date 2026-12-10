"""Exploratory completeness for iNaturalist21 FULL (2,686,843 images, 1,103 classes):
  - All 10 A2-fixed centroid baselines on full 2.68M training set
  - Frozen Dgap kappa=4 on full 2.68M LOO (sum + switch to P_bar if Empty>5%) + ablations + joint bootstrap
  - Full kappa curve [2,3,4,6,8,10,16,24] using val100k queries against full 2.68M bank
Usage: python exp1_inat_full_k4.py [GPU_ID]
"""
import sys, os, json, time, numpy as np
FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results/exp1/inat21_full.json"
sys.path.insert(0, FROZEN)
from dch_v3.core import compute_delta_s, cache_probs_gpu, fuse_probs, run_dch_v3, run_dch_from_P
from dch_v3 import all_centroid_trees, ablation_trees, eval_refs, joint_class_bootstrap, holm_bonferroni

D = os.environ["DCH_DATA"]
W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"
gpu = sys.argv[1] if len(sys.argv) > 1 else "7"
dev = f"cuda:{gpu}"
t0 = time.time()

print("=== iNat21 FULL (N=2,686,843, K=1,103) ===", flush=True)
Xd = np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")
Xc = np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")
Xd_va = np.load(f"{D}/representations/dinov2/inat21_val.npy")
Xc_va = np.load(f"{D}/representations/clipvitL14/inat21_val.npy")
yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
K = 1103
refs = {lv: dict(leaves=np.arange(K), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False)
        for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
pkeys = ["order", "class", "phylum"]

# 1. All 10 A2-fixed centroid baselines on full 2.68M bank
t_c = time.time()
ctrees, creps = all_centroid_trees([Xd, Xc], yt, K)
cent_names = list(ctrees.keys())
cent_scores = {m: eval_refs(ctrees[m], refs, pkeys) for m in cent_names}
best_cent = max(cent_names, key=lambda m: cent_scores[m]["primary"])
print(f"Centroids built in {time.time()-t_c:.1f}s | best={best_cent} ({cent_scores[best_cent]["primary"]:.4f})", flush=True)

# 2. Full kappa curve on val100k queries against full 2.68M bank (fast ~2 min!)
deltas_val = [compute_delta_s(Xd_va, Xd, loo=False, device=dev), compute_delta_s(Xc_va, Xc, loo=False, device=dev)]
print(f"deltas_val={deltas_val}", flush=True)
val_curve = {}
L_k4_val = None
for kap in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 16.0, 24.0):
    L, P_u, inf = run_dch_v3([Xd_va, Xc_va], [Xd, Xc], yt, K, kappa=kap, loo=False, device=dev,
                             centroids_bb_plain=creps["bb_plain"], precomputed_deltas=deltas_val)
    ev = eval_refs(L, refs, pkeys)
    val_curve[str(kap)] = dict(kappa=kap, gammas=inf["gammas"], empty_sum_rate=inf["empty_sum_rate"],
                               kernel_used=inf["kernel_used"], A=inf["tree"]["A"], score=ev)
    if kap == 4.0:
        L_k4_val = L
        P_k4_val = P_u
print("val100k kappa curve:", {k: round(v["score"]["primary"], 4) for k, v in val_curve.items()}, flush=True)

# 3. Full 2.68M LOO at frozen kappa=4 (streamed per-backbone on GPU 7 -> ~10 min)
t_loo = time.time()
deltas_loo = [compute_delta_s(Xd, Xd, loo=True, device=dev), compute_delta_s(Xc, Xc, loo=True, device=dev)]
print(f"deltas_loo={deltas_loo} ({time.time()-t_loo:.1f}s)", flush=True)
L_k4, P_k4, info_k4 = run_dch_v3([Xd, Xc], [Xd, Xc], yt, K, kappa=4.0, loo=True, device=dev,
                                 centroids_bb_plain=creps["bb_plain"], precomputed_deltas=deltas_loo)
print(f"Full 2.68M LOO k=4 done in {time.time()-t_loo:.1f}s | kernel={info_k4["kernel_used"]} | empty_sum={info_k4["empty_sum_rate"]:.4f} | A={info_k4["tree"]["A"]}", flush=True)

abl_trees, _ = ablation_trees(P_k4, K, centroids_bb_plain=creps["bb_plain"])
abl_scores = {m: eval_refs(abl_trees[m], refs, pkeys) for m in abl_trees}
dch_sc = eval_refs(L_k4, refs, pkeys)
boot_cent = {m: joint_class_bootstrap(L_k4, ctrees[m], refs, K, pkeys, B=1000, seed=0) for m in cent_names}
hb = holm_bonferroni({m: boot_cent[m]["p_raw"] for m in cent_names})
for m in cent_names:
    boot_cent[m]["p_holm"] = hb[m]
boot_abl = {m: joint_class_bootstrap(L_k4, abl_trees[m], refs, K, pkeys, B=1000, seed=0)
            for m in ("Global_Prior", "Masked_Prior", "Raw", "Unscaled", "QI_macro", "Log_Lift", "Control_WardRh")}

out = dict(
    benchmark="inat21_full", N=int(len(yt)), K=K, primary_keys=pkeys,
    deltas_loo=deltas_loo, deltas_val=deltas_val, best_centroid=best_cent,
    centroids=cent_scores, dch_loo_k4=dict(score=dch_sc, kernel_used=info_k4["kernel_used"], empty_sum_rate=info_k4["empty_sum_rate"], A=info_k4["tree"]["A"], gammas=info_k4["gammas"]),
    ablations_k4=abl_scores, val100k_kappa_curve=val_curve,
    bootstrap_k4_vs_centroids=boot_cent, bootstrap_k4_vs_ablations=boot_abl,
    seconds=round(time.time() - t0, 2),
)
json.dump(out, open(OUT, "w"), indent=2)
print(f"DONE inat21_full ({out["seconds"]}s): DCH_loo(k=4)={dch_sc["primary"]:.4f} vs {best_cent}={cent_scores[best_cent]["primary"]:.4f}", flush=True)
