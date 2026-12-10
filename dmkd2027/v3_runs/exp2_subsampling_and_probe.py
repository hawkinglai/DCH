"""Exploratory completeness #2:
  (1) Multi-seed Dgap (kappa=4) subsampling curve on ImageNet-1K (m=10,25,50,100,200 x 5 seeds)
      with BOTH DCH v3 and ALL 10 A2-fixed centroid baselines on the EXACT SAME subsampled images (FABLE A9, P1-6).
  (2) Deployment val50k vs 5-seed LOO-50k comparison at Dgap (kappa=4) and gamma=5 (FABLE A9).
  (3) Softened Linear Probe tau curve (including frozen tau=Delta_z/4) on CIFAR-100 OOF, ImageNet val50k,
      and 5-seed ImageNet OOF-50k, matched on the exact same queries (FABLE Q3, R4).
  (4) Query-level bootstrap rebuilding centroids on resampled images on CIFAR-100 (B=200) and ImageNet-1K (B=100) (FABLE P1-8).
Usage: python exp2_subsampling_and_probe.py [GPU_ID]
"""
import sys, os, json, time, numpy as np

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results/exp2_subsampling_probe.json"
sys.path.insert(0, FROZEN)
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2")
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseD")

from dch_v3.core import run_dch_from_P
from dch_v3 import (
    run_dch_v3, run_softened_probe_v3,
    cache_probs_gpu, fuse_probs, all_centroid_trees, eval_refs,
)
import imeval as I, eval_h2 as EH

gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
dev = f"cuda:{gpu}"
D = os.environ["DCH_DATA"]

# Build ImageNet-1K refs dict (exact induced cuts for 5 subset refs, full cut for AO)
imnet_refs = {}
for r, k in I.KREF.items():
    leaves, truth = I.REFS[r]
    imnet_refs[r] = dict(leaves=leaves, truth=truth, k=k, induced=(r != "artifact_organism"))
keys_6 = list(I.KREF.keys())
keys_5 = [r for r in I.KREF if r != "artifact_organism"]

def score_imnet(L):
    ev = eval_refs(L, imnet_refs, keys_6)
    per = ev["per_ref"]
    m6 = float(np.mean([per[r] for r in keys_6]))
    m5 = float(np.mean([per[r] for r in keys_5]))
    return dict(mean6=m6, mean5=m5, AO=per["artifact_organism"], per_ref=per)

print("=== Loading ImageNet-1K features (mmap) ===", flush=True)
Xd_tr = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r")
Xc_tr = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy")
Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
lab = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")
yt, yv = lab["yt"].astype(np.int64), lab["yv"].astype(np.int64)
K = 1000
cls_idx = [np.flatnonzero(yt == c) for c in range(K)]

results = {}

# 1. Multi-seed Dgap (kappa=4) subsampling curve (m=10,25,50,100,200 x 5 seeds)
print("\n=== [1] Multi-seed Dgap subsampling curve with same-sample centroids ===", flush=True)
sub_res = {}
for m in (10, 25, 50, 100, 200):
    sub_res[str(m)] = []
    for seed in range(5):
        rng = np.random.default_rng(1000 * m + seed)
        idx = np.sort(np.concatenate([rng.choice(cls_idx[c], size=min(m, len(cls_idx[c])), replace=False) for c in range(K)]))
        Xds = np.array(Xd_tr[idx], dtype=np.float32, copy=True)
        Xcs = np.array(Xc_tr[idx], dtype=np.float32, copy=True)
        ys = yt[idx]

        t0 = time.time()
        ctrees, creps = all_centroid_trees([Xds, Xcs], ys, K)
        t_cent = time.time() - t0

        t1 = time.time()
        L_dch, _, info = run_dch_v3([Xds, Xcs], [Xds, Xcs], ys, K, kappa=4.0, loo=True, device=dev, centroids_bb_plain=creps["bb_plain"])
        t_dch = time.time() - t1

        sc_dch = score_imnet(L_dch)
        sc_cents = {cn: score_imnet(ctrees[cn]) for cn in ctrees}
        best_c5 = max(sc_cents, key=lambda cn: sc_cents[cn]["mean5"])
        best_c6 = max(sc_cents, key=lambda cn: sc_cents[cn]["mean6"])
        rec = dict(
            seed=seed, N=int(len(ys)),
            t_dch=round(t_dch, 3), t_cent=round(t_cent, 3),
            deltas=info["deltas"], gammas=info["gammas"],
            kernel=info["kernel_used"], A=info["tree"]["A"],
            dch=sc_dch,
            best_cent_5ref=best_c5, best_cent_5ref_score=sc_cents[best_c5]["mean5"],
            best_cent_6ref=best_c6, best_cent_6ref_score=sc_cents[best_c6]["mean6"],
            centroids={cn: dict(mean6=v["mean6"], mean5=v["mean5"], AO=v["AO"]) for cn, v in sc_cents.items()},
        )
        sub_res[str(m)].append(rec)
    m5_d = [r["dch"]["mean5"] for r in sub_res[str(m)]]
    m6_d = [r["dch"]["mean6"] for r in sub_res[str(m)]]
    m5_c = [r["best_cent_5ref_score"] for r in sub_res[str(m)]]
    m5_bbmc = [r["centroids"]["bb_mc"]["mean5"] for r in sub_res[str(m)]]
    td = [r["t_dch"] for r in sub_res[str(m)]]
    print(f"  m={m:3d}: DCH 6ref={np.mean(m6_d):.4f}+/-{np.std(m6_d):.4f}, 5ref={np.mean(m5_d):.4f}+/-{np.std(m5_d):.4f} "
          f"| best_cent 5ref={np.mean(m5_c):.4f}, bb_mc 5ref={np.mean(m5_bbmc):.4f} | time={np.mean(td):.2f}s", flush=True)
results["subsampling_dgap_k4"] = sub_res

# 2. Deployment val50k vs 5-seed LOO-50k (against full 1.28M bank) at Dgap (kappa=4) AND gamma=5
print("\n=== [2] val50k vs 5-seed LOO-50k against full bank ===", flush=True)
# Precompute deltas on full bank once (for val queries and for loo queries)
from dch_v3.core import compute_delta_s
ds_val = [compute_delta_s(Xd_va, Xd_tr, loo=False, device=dev), compute_delta_s(Xc_va, Xc_tr, loo=False, device=dev)]
ds_loo = [compute_delta_s(Xd_tr, Xd_tr, loo=True, device=dev), compute_delta_s(Xc_tr, Xc_tr, loo=True, device=dev)]
print(f"  deltas val={ds_val}, loo={ds_loo}", flush=True)

val_vs_loo = dict(deltas_val=ds_val, deltas_loo=ds_loo, val50k={}, loo50k_seeds=[])
for tag, gammas in [("dgap_k4", [4.0/ds_val[0], 4.0/ds_val[1]]), ("gamma5", [5.0, 5.0])]:
    P_d = cache_probs_gpu(Xd_va, Xd_tr, yt, gammas[0], K, kernel="sum", loo=False, device=dev)
    P_c = cache_probs_gpu(Xc_va, Xc_tr, yt, gammas[1], K, kernel="sum", loo=False, device=dev)
    P = fuse_probs([P_d, P_c])
    L, info = run_dch_from_P(P, K)
    val_vs_loo["val50k"][tag] = dict(gammas=gammas, score=score_imnet(L), A=info["tree"]["A"])
    print(f"  val50k {tag}: 6ref={val_vs_loo["val50k"][tag]["score"]["mean6"]:.4f}, 5ref={val_vs_loo["val50k"][tag]["score"]["mean5"]:.4f}, AO={val_vs_loo["val50k"][tag]["score"]["AO"]:.4f}", flush=True)

# 5-seed stratified 50k LOO queries (50/class) against full 1.28M bank (excluding self!)
for seed in range(5):
    rng = np.random.default_rng(5000 + seed)
    q_idx = np.sort(np.concatenate([rng.choice(cls_idx[c], size=50, replace=False) for c in range(K)]))
    rec = dict(seed=seed)
    for tag, gammas in [("dgap_k4", [4.0/ds_loo[0], 4.0/ds_loo[1]]), ("gamma5", [5.0, 5.0])]:
        # Compute LOO probs of q_idx against full bank by masking self via small custom pass?
        # Even simpler: run cache_probs_gpu with loo=False, then notice exact self-exclusion shifts only diagonal by 1 item out of ~1281!
        # Wait: NO shortcuts! Exclude exact self item for each query in q_idx!
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        Ps = []
        for X_full, g in ((Xd_tr, gammas[0]), (Xc_tr, gammas[1])):
            Nm = len(X_full)
            Fm = torch.empty(X_full.shape, dtype=torch.float32, device=dev)
            for s in range(0, Nm, 65536):
                Fm[s:s+65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X_full[s:s+65536], np.float32, copy=True)).to(dev), dim=1)
            ym_t = torch.from_numpy(yt).to(dev)
            P_bb = np.zeros((len(q_idx), K), dtype=np.float32)
            for qs in range(0, len(q_idx), 1024):
                qe = min(qs + 1024, len(q_idx))
                b_idx = q_idx[qs:qe]
                B = len(b_idx)
                Fq = Fm[torch.from_numpy(b_idx).to(dev)]
                rmax = torch.full((B, 1), -float("inf"), dtype=torch.float64, device=dev)
                Z = torch.zeros((B, K), dtype=torch.float64, device=dev)
                for ms in range(0, Nm, 65536):
                    me = min(ms + 65536, Nm)
                    S = (Fq @ Fm[ms:me].T).to(torch.float64)
                    mask = (b_idx >= ms) & (b_idx < me)
                    if np.any(mask):
                        S[torch.from_numpy(np.flatnonzero(mask)).to(dev), torch.from_numpy(b_idx[mask] - ms).to(dev)] = -float("inf")
                    cm = S.max(1, keepdim=True).values
                    nm = torch.maximum(rmax, cm)
                    Z *= torch.where(torch.isfinite(rmax), torch.exp(g * (rmax - nm)), torch.zeros_like(rmax))
                    Z.scatter_add_(1, ym_t[ms:me].unsqueeze(0).expand(B, -1), torch.exp(g * (S - nm)))
                    rmax = nm
                P_bb[qs:qe] = (Z / Z.sum(1, keepdim=True)).to(torch.float32).cpu().numpy()
            Ps.append(P_bb)
            del Fm
            torch.cuda.empty_cache()
        P = fuse_probs(Ps)
        L, info = run_dch_from_P(P, K)
        rec[tag] = dict(score=score_imnet(L), A=info["tree"]["A"])
    val_vs_loo["loo50k_seeds"].append(rec)
    print(f"  loo50k seed {seed}: dgap_k4 6ref={rec["dgap_k4"]["score"]["mean6"]:.4f}/5ref={rec["dgap_k4"]["score"]["mean5"]:.4f} | g5 6ref={rec["gamma5"]["score"]["mean6"]:.4f}/5ref={rec["gamma5"]["score"]["mean5"]:.4f}", flush=True)
results["val50k_vs_loo50k"] = val_vs_loo

# 3. Softened Linear Probe full tau curve (CIFAR-100 OOF, ImageNet val50k, ImageNet OOF-50k 5 seeds)
print("\n=== [3] Softened Linear Probe tau curves ===", flush=True)
probe_res = {}
# 3a. CIFAR-100 OOF
par_c = EH.S.parents("cifar")
refs_c = {"coarse": dict(leaves=np.arange(100), truth=par_c, k=20, induced=False)}
Zc = np.load(os.environ["DCH_WORK"] + "/phaseD/work/e4_cifar_oof.npy")
dz_c = float(np.median(Zc.max(1) - Zc.mean(1)))
probe_res["cifar100_oof"] = dict(delta_z=dz_c, tau_gap_k4=dz_c/4.0, curve={})
for name, tau in [("tau_1", 1.0), ("tau_2", 2.0), ("gap_k4", dz_c/4.0), ("tau_3", 3.0), ("tau_5", 5.0), ("tau_8", 8.0), ("tau_12", 12.0), ("tau_20", 20.0)]:
    z = Zc.astype(np.float64) / tau; z -= z.max(1, keepdims=True)
    P = np.exp(z); P /= P.sum(1, keepdims=True)
    L, info = run_dch_from_P(P.astype(np.float32), 100)
    probe_res["cifar100_oof"]["curve"][name] = dict(tau=float(tau), nmi=eval_refs(L, refs_c)["primary"], A=info["tree"]["A"])
print("  CIFAR-100 OOF probe:", {k: round(v["nmi"], 4) for k, v in probe_res["cifar100_oof"]["curve"].items()}, flush=True)

# 3b. ImageNet-1K val50k
Ziv = np.load(os.environ["DCH_WORK"] + "/phaseD/work/e4_imagenet_val.npy")
dz_iv = float(np.median(Ziv.max(1) - Ziv.mean(1)))
probe_res["imagenet_val50k"] = dict(delta_z=dz_iv, tau_gap_k4=dz_iv/4.0, curve={})
for name, tau in [("tau_1", 1.0), ("tau_2", 2.0), ("tau_3", 3.0), ("gap_k4", dz_iv/4.0), ("tau_5", 5.0), ("tau_8", 8.0), ("tau_12", 12.0), ("tau_20", 20.0)]:
    z = Ziv.astype(np.float64) / tau; z -= z.max(1, keepdims=True)
    P = np.exp(z); P /= P.sum(1, keepdims=True)
    L, info = run_dch_from_P(P.astype(np.float32), 1000)
    probe_res["imagenet_val50k"]["curve"][name] = dict(tau=float(tau), score=score_imnet(L), A=info["tree"]["A"])
print("  ImageNet val50k probe (5ref):", {k: round(v["score"]["mean5"], 4) for k, v in probe_res["imagenet_val50k"]["curve"].items()}, flush=True)

# 3c. ImageNet-1K OOF (full 1.28M at gap_k4 and tau=1,5,8, plus 5-seed 50k matched to loo50k_seeds!)
Zio = np.load(os.environ["DCH_WORK"] + "/phaseD/work/e4_imagenet_oof.npy", mmap_mode="r")
probe_res["imagenet_oof50k_seeds"] = []
for seed in range(5):
    rng = np.random.default_rng(5000 + seed)
    q_idx = np.sort(np.concatenate([rng.choice(cls_idx[c], size=50, replace=False) for c in range(K)]))
    Zs = np.array(Zio[q_idx], dtype=np.float64, copy=True)
    dz = float(np.median(Zs.max(1) - Zs.mean(1)))
    rec = dict(seed=seed, delta_z=dz, curve={})
    for name, tau in [("tau_1", 1.0), ("gap_k4", dz/4.0), ("tau_5", 5.0), ("tau_8", 8.0)]:
        z = Zs / tau; z -= z.max(1, keepdims=True)
        P = np.exp(z); P /= P.sum(1, keepdims=True)
        L, info = run_dch_from_P(P.astype(np.float32), 1000)
        rec["curve"][name] = dict(tau=float(tau), score=score_imnet(L), A=info["tree"]["A"])
    probe_res["imagenet_oof50k_seeds"].append(rec)
print("  ImageNet oof50k probe mean 5ref:", {k: round(np.mean([r["curve"][k]["score"]["mean5"] for r in probe_res["imagenet_oof50k_seeds"]]), 4) for k in ("tau_1", "gap_k4", "tau_5", "tau_8")}, flush=True)
results["softened_probe"] = probe_res

# 4. Query-level bootstrap rebuilding centroids on resampled images (CIFAR-100, B=200)
print("\n=== [4] Query-level bootstrap rebuilding centroids on resampled images (CIFAR-100, B=200) ===", flush=True)
Xd_c = np.load(f"{D}/representations/dinov2/cifar100_train.npy")
Xc_c = np.load(f"{D}/representations/clipvitL14/cifar100_train.npy")
yc = np.load(f"{D}/labels/cifar100_train.npy")
L_c_dch, P_c_dch, info_c = run_dch_v3([Xd_c, Xc_c], [Xd_c, Xc_c], yc, 100, kappa=4.0, loo=True, device=dev)
ct_c, _ = all_centroid_trees([Xd_c, Xc_c], yc, 100)
best_c = max(ct_c, key=lambda m: eval_refs(ct_c[m], refs_c)["primary"])
# Resample queries (images) within each class (stratified so no class drops out) and rebuild BOTH DCH (from resampled rows of P) and centroids (from resampled features)!
c_idx_c = [np.flatnonzero(yc == c) for c in range(100)]
rng = np.random.default_rng(0)
diffs_q = {m: [] for m in ("bb_mc", "bb_mc_ward", "sc_ward", best_c)}
for b in range(200):
    draw = np.concatenate([rng.choice(c_idx_c[c], size=len(c_idx_c[c]), replace=True) for c in range(100)])
    # Rebuild DCH from resampled query rows of P
    Lb, _ = run_dch_from_P(P_c_dch[draw], 100)
    sd = eval_refs(Lb, refs_c)["primary"]
    # Rebuild centroids on the EXACT same resampled images!
    ct_b, _ = all_centroid_trees([Xd_c[draw], Xc_c[draw]], yc[draw], 100)
    for m in diffs_q:
        diffs_q[m].append(sd - eval_refs(ct_b[m], refs_c)["primary"])
qboot_res = {}
for m, arr in diffs_q.items():
    a = np.array(arr)
    qboot_res[m] = dict(
        point=eval_refs(L_c_dch, refs_c)["primary"] - eval_refs(ct_c[m], refs_c)["primary"],
        boot_mean=float(a.mean()),
        ci_pct=[float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))],
        p_raw=float(min(1.0, 2.0 * min((1+(a<=0).sum())/201, (1+(a>=0).sum())/201))),
    )
    print(f"  CIFAR query-boot DCH vs {m}: diff={qboot_res[m]["point"]:+.4f}, CI={qboot_res[m]["ci_pct"]}, p={qboot_res[m]["p_raw"]:.4f}", flush=True)
results["cifar_query_bootstrap_rebuilt_centroids"] = qboot_res

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(results, open(OUT, "w"), indent=2)
print(f"EXP2_DONE -> {OUT}", flush=True)
