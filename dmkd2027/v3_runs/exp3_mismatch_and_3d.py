"""Exploratory completeness #3:
  (1) Multi-seed (5 bank draws) exponentially imbalanced ImageNet-1K bank + skewed query streams,
      recording bootstrap collapse rates for QI-micro, Global-Prior, Masked-Prior, Raw (FABLE A6, P1-2).
  (2) High-kappa vs shared-gamma bootstrap collapse rate comparison on ImageNet-1K (FABLE A5).
  (3) 3D WordNet depth 5 / 6 / 7 & shortest-path sensitivity on ShapeNet55 & ModelNet40 (FABLE P1-13).
Usage: python exp3_mismatch_and_3d.py [GPU_ID]
"""
import sys, os, json, time, collections, numpy as np

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results/exp3_mismatch_3d.json"
sys.path.insert(0, FROZEN)
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2")

from dch_v3.core import run_dch_from_P
from dch_v3 import (
    compute_delta_s, cache_probs_gpu, fuse_probs,
    all_centroid_trees, eval_refs,
)
import imeval as I
from nltk.corpus import wordnet as wn

D = os.environ["DCH_DATA"]
F3D = os.environ["DCH_WORK"] + "/phaseB/tfcw_standalone/feat"
E3D = os.environ["DCH_WORK"] + "/phaseB/eval3d"
gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
dev = f"cuda:{gpu}"

imnet_refs = {r: dict(leaves=I.REFS[r][0], truth=I.REFS[r][1], k=k, induced=(r != "artifact_organism")) for r, k in I.KREF.items()}
keys_6 = list(I.KREF.keys())
keys_5 = [r for r in I.KREF if r != "artifact_organism"]

def sc_im(L):
    per = eval_refs(L, imnet_refs, keys_6)["per_ref"]
    return dict(mean6=float(np.mean([per[r] for r in keys_6])),
                mean5=float(np.mean([per[r] for r in keys_5])),
                AO=float(per["artifact_organism"]))

results = {}

# (1) 3D WordNet depth 5 / 6 / 7 and shortest-path vs hypernym-path sensitivity (P1-13)
print("=== [1] 3D WordNet depth sensitivity (ShapeNet55 & ModelNet40) ===", flush=True)
wn_sens = {}
for ds in ("shapenet55", "modelnet40"):
    X = np.load(f"{F3D}/{ds}_train.npy")
    y = np.load(f"{F3D}/{ds}_train_y.npy").astype(np.int64)
    cm = json.load(open(f"{E3D}/coarse_maps_FROZEN.json"))[ds]
    K = len(cm["classes"])
    syns = [wn.synset(c["synset"]) if c.get("synset") else None for c in cm["classes"]]
    valid_lvs = np.array([i for i, s in enumerate(syns) if s is not None], dtype=np.int64)
    # Precompute frozen DCH v3 (k=4) + 5 centroids
    ct, cr = all_centroid_trees([X], y, K)
    deltas = [compute_delta_s(X, X, loo=True, device=dev)]
    from dch_v3 import run_dch_v3
    L_dch, _, info = run_dch_v3([X], [X], y, K, kappa=4.0, loo=True, device=dev, centroids_bb_plain=cr["bb_plain"], precomputed_deltas=deltas)
    wn_sens[ds] = {}
    for mode in ("longest_path", "shortest_path"):
        for depth in (5, 6, 7):
            grps = []
            for i in valid_lvs:
                paths = syns[i].hypernym_paths()
                p = max(paths, key=len) if mode == "longest_path" else min(paths, key=len)
                anc = p[min(depth, len(p) - 1)].name()
                grps.append(anc)
            u = sorted(set(grps)); mp = {g: i for i, g in enumerate(u)}
            par = np.array([mp[g] for g in grps], dtype=np.int64)
            kc = len(u)
            if 2 <= kc < len(valid_lvs):
                ref = {"wn": dict(leaves=valid_lvs, truth=par, k=kc, induced=False)}
                c_sc = {m: eval_refs(ct[m], ref)["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")}
                wn_sens[ds][f"{mode}_d{depth}"] = dict(
                    num_groups=kc, dch_k4=eval_refs(L_dch, ref)["primary"],
                    best_cent=max(c_sc, key=c_sc.get), best_cent_score=max(c_sc.values()),
                    centroids=c_sc,
                )
    print(f"  {ds}:", {k: (v["num_groups"], round(v["dch_k4"], 3), round(v["best_cent_score"], 3)) for k, v in wn_sens[ds].items()}, flush=True)
results["wordnet_3d_sensitivity"] = wn_sens

# (2) Multi-seed (5 draws) exponentially imbalanced ImageNet-1K bank (10..500/cls) + val50k queries
print("\n=== [2] 5-seed exponentially imbalanced ImageNet bank (val50k queries) ===", flush=True)
Xd_tr = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r")
Xc_tr = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy")
Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
lab = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")
yt, yv = lab["yt"].astype(np.int64), lab["yv"].astype(np.int64)
K = 1000
cls_idx = [np.flatnonzero(yt == c) for c in range(K)]

exp_bank_runs = []
for seed in range(5):
    rng = np.random.default_rng(700 + seed)
    # Exponentially imbalanced counts from 500 down to 10 across random permutation of classes
    perm = rng.permutation(K)
    counts = np.round(500.0 * (10.0 / 500.0) ** (np.arange(K) / (K - 1))).astype(int)
    idx = []
    for rank, c in enumerate(perm):
        m = min(counts[rank], len(cls_idx[c]))
        idx.append(rng.choice(cls_idx[c], size=m, replace=False))
    idx = np.sort(np.concatenate(idx))
    Xdm = np.array(Xd_tr[idx], np.float32, copy=True)
    Xcm = np.array(Xc_tr[idx], np.float32, copy=True)
    ym = yt[idx]
    dd = compute_delta_s(Xd_va, Xdm, loo=False, device=dev)
    dc = compute_delta_s(Xc_va, Xcm, loo=False, device=dev)
    rec = dict(seed=seed, M=int(len(ym)), deltas=[dd, dc], settings={})
    for kern in ("sum", "mean"):
        for kap in (4.0, 10.0):
            Pd = cache_probs_gpu(Xd_va, Xdm, ym, kap/dd, K, kernel=kern, loo=False, device=dev)
            Pc = cache_probs_gpu(Xc_va, Xcm, ym, kap/dc, K, kernel=kern, loo=False, device=dev)
            P = fuse_probs([Pd, Pc])
            s_out = {}
            for nl in ("QI-micro", "Global-Prior", "Masked-Prior", "Raw"):
                sc = "unscaled" if nl == "Raw" else "row-L2"
                L, inf = run_dch_from_P(P, K, null=nl, scaling=sc)
                s_out[nl] = dict(**sc_im(L), A=inf["tree"]["A"], collapsed_AO=bool(sc_im(L)["AO"] < 0.5))
            rec["settings"][f"{kern}_k{int(kap)}"] = s_out
    exp_bank_runs.append(rec)
    print(f"  seed {seed} (M={len(ym)}): sum_k4 AO={{QI:{rec["settings"]["sum_k4"]["QI-micro"]["AO"]:.3f}, GP:{rec["settings"]["sum_k4"]["Global-Prior"]["AO"]:.3f}, Raw:{rec["settings"]["sum_k4"]["Raw"]["AO"]:.3f}}} "
          f"| mean_k4 AO={{QI:{rec["settings"]["mean_k4"]["QI-micro"]["AO"]:.3f}, GP:{rec["settings"]["mean_k4"]["Global-Prior"]["AO"]:.3f}}}", flush=True)
results["exp_imbalanced_bank_5seeds"] = exp_bank_runs

# (3) Skewed query streams on balanced bank (val50k skewed by 4 regimes x 5 seeds, at Dgap k=4)
print("\n=== [3] Skewed query streams (val50k, 4 regimes x 5 seeds, Dgap k=4) ===", flush=True)
dd_v = compute_delta_s(Xd_va, Xd_tr, loo=False, device=dev)
dc_v = compute_delta_s(Xc_va, Xc_tr, loo=False, device=dev)
Pd_v = cache_probs_gpu(Xd_va, Xd_tr, yt, 4.0/dd_v, K, kernel="sum", loo=False, device=dev)
Pc_v = cache_probs_gpu(Xc_va, Xc_tr, yt, 4.0/dc_v, K, kernel="sum", loo=False, device=dev)
P_val_k4 = fuse_probs([Pd_v, Pc_v])

val_cls_idx = [np.flatnonzero(yv == c) for c in range(K)]
# Map each class to artifact vs organism for domain skew
ao_leaves, ao_truth = I.REFS["artifact_organism"]
ao_map = dict(zip(ao_leaves.tolist(), ao_truth.tolist()))
skew_res = {}
for regime in ("zipf_1.0", "zipf_1.5", "ao_skew_10x", "head_50_20x"):
    skew_res[regime] = []
    for seed in range(5):
        rng = np.random.default_rng(9000 + seed)
        if regime.startswith("zipf"):
            alpha = float(regime.split("_")[1])
            perm = rng.permutation(K)
            w = np.zeros(K)
            w[perm] = 1.0 / (np.arange(1, K + 1) ** alpha)
        elif regime == "ao_skew_10x":
            w = np.array([10.0 if ao_map.get(c, 0) == 1 else 1.0 for c in range(K)])
        else:
            head = set(rng.choice(K, size=50, replace=False).tolist())
            w = np.array([20.0 if c in head else 1.0 for c in range(K)])
        w /= w.sum()
        # Sample 50,000 queries with replacement according to class weights (ensure >=1 query per class? No, true deployment skew!)
        q_cls = rng.choice(K, size=50000, replace=True, p=w)
        q_idx = np.array([val_cls_idx[c][rng.integers(0, len(val_cls_idx[c]))] for c in q_cls])
        Ps = P_val_k4[q_idx]
        rec = dict(seed=seed)
        for nl in ("QI-micro", "Global-Prior", "Masked-Prior", "Raw"):
            sc = "unscaled" if nl == "Raw" else "row-L2"
            L, inf = run_dch_from_P(Ps, K, null=nl, scaling=sc)
            s = sc_im(L)
            rec[nl] = dict(**s, A=inf["tree"]["A"], collapsed_AO=bool(s["AO"] < 0.5))
        skew_res[regime].append(rec)
    print(f"  {regime:12s}: mean5 QI={np.mean([r["QI-micro"]["mean5"] for r in skew_res[regime]]):.3f}, "
          f"GP={np.mean([r["Global-Prior"]["mean5"] for r in skew_res[regime]]):.3f}, "
          f"Raw={np.mean([r["Raw"]["mean5"] for r in skew_res[regime]]):.3f} | "
          f"AO_collapse QI={sum(r["QI-micro"]["collapsed_AO"] for r in skew_res[regime])}/5, "
          f"GP={sum(r["Global-Prior"]["collapsed_AO"] for r in skew_res[regime])}/5, "
          f"Raw={sum(r["Raw"]["collapsed_AO"] for r in skew_res[regime])}/5", flush=True)
results["skewed_query_streams_5seeds"] = skew_res

# (4) High-kappa vs shared-gamma collapse curve on val50k (FABLE A5)
print("\n=== [4] High-kappa vs shared-gamma collapse curve on val50k (FABLE A5) ===", flush=True)
a5_res = dict(deltas=[dd_v, dc_v], dgap={}, shared_gamma={})
for kap in (2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 16.0, 24.0, 36.0, 48.0):
    Pd = cache_probs_gpu(Xd_va, Xd_tr, yt, kap/dd_v, K, kernel="sum", loo=False, device=dev)
    Pc = cache_probs_gpu(Xc_va, Xc_tr, yt, kap/dc_v, K, kernel="sum", loo=False, device=dev)
    P = fuse_probs([Pd, Pc])
    L_qi, inf = run_dch_from_P(P, K, null="QI-micro", scaling="row-L2")
    L_gp, _ = run_dch_from_P(P, K, null="Global-Prior", scaling="row-L2")
    a5_res["dgap"][str(kap)] = dict(gammas=[kap/dd_v, kap/dc_v], A=inf["tree"]["A"], qi=sc_im(L_qi), gp=sc_im(L_gp))
for g in (5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0):
    Pd = cache_probs_gpu(Xd_va, Xd_tr, yt, g, K, kernel="sum", loo=False, device=dev)
    Pc = cache_probs_gpu(Xc_va, Xc_tr, yt, g, K, kernel="sum", loo=False, device=dev)
    P = fuse_probs([Pd, Pc])
    L_qi, inf = run_dch_from_P(P, K, null="QI-micro", scaling="row-L2")
    L_gp, _ = run_dch_from_P(P, K, null="Global-Prior", scaling="row-L2")
    a5_res["shared_gamma"][str(g)] = dict(gamma=g, A=inf["tree"]["A"], qi=sc_im(L_qi), gp=sc_im(L_gp))
print("  Dgap AO:", {k: round(v["qi"]["AO"], 3) for k, v in a5_res["dgap"].items()}, flush=True)
print("  Shared-gamma AO:", {k: round(v["qi"]["AO"], 3) for k, v in a5_res["shared_gamma"].items()}, flush=True)
results["a5_high_sharpness_collapse"] = a5_res

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(results, open(OUT, "w"), indent=2)
print(f"EXP3_DONE -> {OUT}", flush=True)
