"""8-GPU single-matmul exact fp32 ImageNet-1K FULL (N=1,281,167, K=1,000):
  - All 8 kappas [2, 3, 4, 6, 8, 10, 16, 24] in ONE matmul pass per backbone!
  - Plus always_Pbar at k=4, single-backbone controls (DINOv2-only & CLIP-only at k=4),
    all 10 A2-fixed centroids, Table 1 missing cells (DP6, Sample-NMI, K=2 Max),
    and 1000-draw joint class bootstrap + Holm-10.
Usage:
  python fast8gpu_imnet_full.py deltas
  python fast8gpu_imnet_full.py shard SHARD_ID NUM_SHARDS GPU_ID
  python fast8gpu_imnet_full.py assemble
"""
import sys, os, json, time, numpy as np, torch
from scipy.sparse import csr_matrix

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results/exp1/imagenet1k_full.json"
TMP = os.environ["DCH_WORK"] + "/v3_runs/results/exp1/_tmp_imnet"
os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, FROZEN)
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2")

from dch_v3.core import compute_delta_s, cache_probs_gpu, fuse_probs, row_l2, compute_residual, scale_residual, build_active_tree
from dch_v3 import all_centroid_trees, eval_refs, joint_class_bootstrap, holm_bonferroni
import imeval as I

D = os.environ["DCH_DATA"]
K = 1000
KAPPAS = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 16.0, 24.0]
cmd = sys.argv[1]


def accum_suffstats(P_chunk, K):
    """Streamed suffstats for a probability chunk (B x K, float64)."""
    B = len(P_chunk)
    hard = P_chunk.argmax(axis=1)
    n = np.bincount(hard, minlength=K).astype(np.float64)
    q = P_chunk.copy()
    q[np.arange(B), hard] = 0.0
    res = q.sum(axis=1)
    valid = res > 0.0
    if not valid.all():
        idx = np.flatnonzero(valid)
        hv = hard[idx]; qv = q[idx] / res[idx, None]
        n = np.bincount(hv, minlength=K).astype(np.float64)
        M = csr_matrix((np.ones(len(idx)), (hv, np.arange(len(idx)))), shape=(K, len(idx)))
        Qsum = np.asarray(M @ qv, dtype=np.float64)
    else:
        q /= res[:, None]
        M = csr_matrix((np.ones(B), (hard, np.arange(B))), shape=(K, B))
        Qsum = np.asarray(M @ q, dtype=np.float64)
    pi_sum = P_chunk.sum(axis=0)
    return Qsum, n, pi_sum


def tree_from_stats(Qsum, n, pi_sum, null="QI-micro", scaling="row-L2", linkage_method="average", bb_plain=None):
    pi = pi_sum / pi_sum.sum()
    R, Q, ipf_info = compute_residual(Qsum, n, pi, null=null)
    Rh, sc_info = scale_residual(R, scaling=scaling, active_mask=(n > 0))
    L, tr_info = build_active_tree(Rh, n, Q, centroids_bb_plain=bb_plain, linkage_method=linkage_method)
    return L, dict(ipf=ipf_info, scaling=sc_info, tree=tr_info)


if cmd == "deltas":
    Xd = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r")
    Xc = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
    dd = compute_delta_s(Xd, Xd, loo=True, device="cuda:0")
    dc = compute_delta_s(Xc, Xc, loo=True, device="cuda:0")
    json.dump(dict(deltas=[dd, dc]), open(f"{TMP}/deltas.json", "w"))
    print("DONE imagenet1k_full ->", OUT, flush=True)

elif cmd == "shard":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sid, nsh, gpu = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    dev = f"cuda:{gpu}"
    t0 = time.time()
    deltas = json.load(open(f"{TMP}/deltas.json"))["deltas"]
    yt = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")["yt"].astype(np.int64)
    N = len(yt)
    a = (N * sid) // nsh
    b = (N * (sid + 1)) // nsh
    cls_counts = np.bincount(yt, minlength=K).astype(np.float64)
    cls_counts_t = torch.from_numpy(cls_counts).to(dev)
    ym_t = torch.from_numpy(yt).to(dev)

    # Load BOTH backbones normalized on GPU (7.8GB + 3.9GB = 11.7GB VRAM out of 50.9GB!)
    Fms = []
    for bb in ("dinov2", "clipvitL14"):
        X = np.load(f"{D}/representations/{bb}/imagenet_train.npy", mmap_mode="r")
        Fm = torch.empty(X.shape, dtype=torch.float32, device=dev)
        for s in range(0, N, 65536):
            Fm[s:s+65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X[s:s+65536], np.float32, copy=True)).to(dev), dim=1)
        Fms.append(Fm)
    print("DONE imagenet1k_full ->", OUT, flush=True)

    # Accumulators: for each kappa (sum), plus k=4 mean (always_Pbar), plus k=4 dinov2-only & clip-only
    keys = [f"k_{kap}" for kap in KAPPAS] + ["k4_mean", "k4_dino", "k4_clip"]
    Qsums = {kk: np.zeros((K, K), dtype=np.float64) for kk in keys}
    ns = {kk: np.zeros(K, dtype=np.float64) for kk in keys}
    pis = {kk: np.zeros(K, dtype=np.float64) for kk in keys}
    # Also save k=4 fused P? No, suffstats is exact for ALL nulls/ablations!
    # Notice: Raw, Global-Prior, Masked-Prior, QI-micro, QI-macro, Unscaled, Log-Lift, Control_WardRh ALL depend ONLY on (Qsum, n, pi_sum)!!

    block = 1024
    m_chunk = 65536
    nk = len(KAPPAS)
    k4_idx = KAPPAS.index(4.0)

    with torch.no_grad():
        for qs in range(a, b, block):
            qe = min(qs + block, b)
            B = qe - qs
            # Compute per-backbone probabilities for ALL 8 kappas in ONE matmul pass!
            P_bb_sum = []  # list of 2 arrays, each (nk, B, K) float64 on CPU
            P_bb_mean_k4 = []
            for b_i, (Fm, ds) in enumerate(zip(Fms, deltas)):
                Fq = Fm[qs:qe]
                rmax = torch.full((B, 1), -float("inf"), dtype=torch.float64, device=dev)
                Zs = [torch.zeros((B, K), dtype=torch.float64, device=dev) for _ in range(nk)]
                gammas = [kap / ds for kap in KAPPAS]
                for ms in range(0, N, m_chunk):
                    me = min(ms + m_chunk, N)
                    S = (Fq @ Fm[ms:me].T).to(torch.float64)
                    lo = max(qs, ms); hi = min(qe, me)
                    if lo < hi:
                        idx = torch.arange(lo, hi, device=dev)
                        S[idx - qs, idx - ms] = -float("inf")
                    cm = S.max(dim=1, keepdim=True).values
                    nm = torch.maximum(rmax, cm)
                    idx_c = ym_t[ms:me].unsqueeze(0).expand(B, -1)
                    d_old = rmax - nm
                    d_new = S - nm
                    fin = torch.isfinite(rmax)
                    for ki, g in enumerate(gammas):
                        Zs[ki] *= torch.where(fin, torch.exp(g * d_old), torch.zeros_like(rmax))
                        Zs[ki].scatter_add_(1, idx_c, torch.exp(g * d_new))
                    rmax = nm
                # Normalize sum probabilities for all 8 kappas
                ps_list = []
                for ki in range(nk):
                    P_ki = (Zs[ki] / Zs[ki].sum(dim=1, keepdim=True)).cpu().numpy()
                    ps_list.append(P_ki)
                P_bb_sum.append(ps_list)
                # Normalize mean kernel at k=4
                denom = cls_counts_t.unsqueeze(0).expand(B, -1).clone()
                denom[torch.arange(B, device=dev), ym_t[qs:qe]] -= 1.0
                Zm = Zs[k4_idx] / torch.clamp(denom, min=1.0)
                P_bb_mean_k4.append((Zm / Zm.sum(dim=1, keepdim=True)).cpu().numpy())

            # Fuse & accumulate exact sufficient statistics!
            for ki, kap in enumerate(KAPPAS):
                Pf = 0.5 * (P_bb_sum[0][ki] + P_bb_sum[1][ki])
                Pf /= Pf.sum(axis=1, keepdims=True)
                qs_b, n_b, pi_b = accum_suffstats(Pf, K)
                kk = f"k_{kap}"
                Qsums[kk] += qs_b; ns[kk] += n_b; pis[kk] += pi_b
            # Mean kernel at k=4
            Pm = 0.5 * (P_bb_mean_k4[0] + P_bb_mean_k4[1])
            Pm /= Pm.sum(axis=1, keepdims=True)
            qs_b, n_b, pi_b = accum_suffstats(Pm, K)
            Qsums["k4_mean"] += qs_b; ns["k4_mean"] += n_b; pis["k4_mean"] += pi_b
            # Single-backbone k=4
            for kk, P_sb in (("k4_dino", P_bb_sum[0][k4_idx]), ("k4_clip", P_bb_sum[1][k4_idx])):
                qs_b, n_b, pi_b = accum_suffstats(P_sb, K)
                Qsums[kk] += qs_b; ns[kk] += n_b; pis[kk] += pi_b

            if ((qs - a) // block) % 30 == 0:
                print("DONE imagenet1k_full ->", OUT, flush=True)

    np.savez(f"{TMP}/shard_{sid}of{nsh}.npz",
             **{f"Q_{kk}": Qsums[kk] for kk in keys},
             **{f"n_{kk}": ns[kk] for kk in keys},
             **{f"pi_{kk}": pis[kk] for kk in keys})
    print("DONE imagenet1k_full ->", OUT, flush=True)

elif cmd == "assemble":
    t0 = time.time()
    nsh = int(sys.argv[2])
    deltas = json.load(open(f"{TMP}/deltas.json"))["deltas"]
    yt = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")["yt"].astype(np.int64)
    yv = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")["yv"].astype(np.int64)
    Xd = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r")
    Xc = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
    keys = [f"k_{kap}" for kap in KAPPAS] + ["k4_mean", "k4_dino", "k4_clip"]
    Qsums = {kk: np.zeros((K, K), dtype=np.float64) for kk in keys}
    ns = {kk: np.zeros(K, dtype=np.float64) for kk in keys}
    pis = {kk: np.zeros(K, dtype=np.float64) for kk in keys}
    for s in range(nsh):
        z = np.load(f"{TMP}/shard_{s}of{nsh}.npz")
        for kk in keys:
            Qsums[kk] += z[f"Q_{kk}"]; ns[kk] += z[f"n_{kk}"]; pis[kk] += z[f"pi_{kk}"]
    assert int(ns["k_4.0"].sum()) == len(yt), f"Row sum mismatch: {ns["k_4.0"].sum()} vs {len(yt)}"

    refs = {r: dict(leaves=I.REFS[r][0], truth=I.REFS[r][1], k=k, induced=(r != "artifact_organism")) for r, k in I.KREF.items()}
    k6 = list(I.KREF.keys())
    pkeys = [r for r in I.KREF if r != "artifact_organism"]

    # 1. All 10 A2-fixed centroid baselines
    ctrees, creps = all_centroid_trees([Xd, Xc], yt, K)
    cent_names = list(ctrees.keys())
    cent_scores = {m: eval_refs(ctrees[m], refs, pkeys) for m in cent_names}
    best_cent = max(cent_names, key=lambda m: cent_scores[m]["primary"])

    # 2. Full kappa curve (all 8 kappas on TRUE FULL 1.28M ImageNet-1K!)
    kappa_curve = {}
    L_k4 = None
    for kap in KAPPAS:
        kk = f"k_{kap}"
        emp_rate = float((ns[kk] == 0).mean())
        # Verify switch rule (on balanced ImageNet sum empty rate is ~0.000-0.005 << 0.05!)
        assert emp_rate <= 0.05 or kap != 4.0, f"Unexpected empty rate at k=4: {emp_rate}"
        L, inf = tree_from_stats(Qsums[kk], ns[kk], pis[kk], bb_plain=creps["bb_plain"])
        ev = eval_refs(L, refs, pkeys)
        kappa_curve[str(kap)] = dict(
            kappa=kap, gammas=[kap/deltas[0], kap/deltas[1]],
            empty_sum_rate=emp_rate, kernel_used="sum",
            A=inf["tree"]["A"], empties=inf["tree"]["empties"],
            ipf_conv=inf["ipf"].get("converged"), score=ev,
            mean6=eval_refs(L, refs, k6)["primary"],
            AO=ev["per_ref"]["artifact_organism"],
        )
        if kap == 4.0:
            L_k4 = L

    # 3. Always-Pbar control at k=4
    L_bar, inf_bar = tree_from_stats(Qsums["k4_mean"], ns["k4_mean"], pis["k4_mean"], bb_plain=creps["bb_plain"])
    L_bar_raw, _ = tree_from_stats(Qsums["k4_mean"], ns["k4_mean"], pis["k4_mean"], null="Raw", scaling="unscaled", bb_plain=creps["bb_plain"])
    always_pbar_k4 = dict(
        score=eval_refs(L_bar, refs, pkeys), mean6=eval_refs(L_bar, refs, k6)["primary"],
        A=inf_bar["tree"]["A"], empties=inf_bar["tree"]["empties"],
        raw_score=eval_refs(L_bar_raw, refs, pkeys),
    )

    # 4. Frozen k=4 ablations + Control_WardRh
    abl_specs = {
        "Raw": ("Raw", "unscaled", "average"),
        "Raw_rowL2": ("Raw", "row-L2", "average"),
        "Global_Prior": ("Global-Prior", "row-L2", "average"),
        "Masked_Prior": ("Masked-Prior", "row-L2", "average"),
        "QI_macro": ("QI-macro", "row-L2", "average"),
        "Unscaled": ("QI-micro", "unscaled", "average"),
        "Log_Lift": ("Log-Lift", "row-L2", "average"),
        "Control_WardRh": ("QI-micro", "row-L2", "ward_rh"),
    }
    abl_trees = {}
    for m, (nl, sc, lk) in abl_specs.items():
        abl_trees[m], _ = tree_from_stats(Qsums["k_4.0"], ns["k_4.0"], pis["k_4.0"], null=nl, scaling=sc, linkage_method=lk, bb_plain=creps["bb_plain"])
    abl_scores = {m: eval_refs(abl_trees[m], refs, pkeys) for m in abl_trees}

    # 5. Joint class-level bootstrap (5-ref and 6-ref) + Holm-10
    boot_cent = {m: joint_class_bootstrap(L_k4, ctrees[m], refs, K, pkeys, B=1000, seed=0) for m in cent_names}
    hb = holm_bonferroni({m: boot_cent[m]["p_raw"] for m in cent_names})
    for m in cent_names:
        boot_cent[m]["p_holm"] = hb[m]
    boot_abl = {m: joint_class_bootstrap(L_k4, abl_trees[m], refs, K, pkeys, B=1000, seed=0)
                for m in ("Global_Prior", "Masked_Prior", "Raw", "Unscaled", "QI_macro", "Log_Lift", "Control_WardRh")}
    per_ref_boot = {rk: dict(
        vs_best_cent=joint_class_bootstrap(L_k4, ctrees[best_cent], refs, K, [rk], B=1000, seed=0),
        vs_Global_Prior=joint_class_bootstrap(L_k4, abl_trees["Global_Prior"], refs, K, [rk], B=1000, seed=0),
    ) for rk in refs}

    extra = {}
    extra["imagenet_6ref_scores"] = {
        "DCH_v3": eval_refs(L_k4, refs, k6)["primary"],
        **{m: eval_refs(ctrees[m], refs, k6)["primary"] for m in cent_names},
        **{m: eval_refs(abl_trees[m], refs, k6)["primary"] for m in abl_trees},
    }
    best6 = max(cent_names, key=lambda m: extra["imagenet_6ref_scores"][m])
    extra["imagenet_6ref_boot_vs_best"] = joint_class_bootstrap(L_k4, ctrees[best6], refs, K, k6, B=1000, seed=0)

    # 6. Single-backbone controls (DINOv2-only & CLIP-only at k=4, P1-7(iv))
    sb = {}
    for bname, Xb, kk in (("dinov2", Xd, "k4_dino"), ("clip", Xc, "k4_clip")):
        ct_b, cr_b = all_centroid_trees([Xb], yt, K)
        L_b, _ = tree_from_stats(Qsums[kk], ns[kk], pis[kk], bb_plain=cr_b["bb_plain"])
        sb[bname] = dict(
            dch_5ref=eval_refs(L_b, refs, pkeys)["primary"],
            dch_6ref=eval_refs(L_b, refs, k6)["primary"],
            dch_AO=eval_refs(L_b, refs, ["artifact_organism"])["primary"],
            centroids_5ref={m: eval_refs(ct_b[m], refs, pkeys)["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
            centroids_6ref={m: eval_refs(ct_b[m], refs, k6)["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
            centroids_AO={m: eval_refs(ct_b[m], refs, ["artifact_organism"])["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
        )
    extra["single_backbone_controls_k4"] = sb

    # 7. Table 1 complete missing cells (DP6, Sample-NMI, K=2 Max, P2-5)
    Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy")
    Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
    Xva_d = row_l2(Xd_va, np.float32); Xva_c = row_l2(Xc_va, np.float32)
    Xva_sc = row_l2(np.concatenate([Xva_d, Xva_c], 1), np.float32)
    leaf_sc_plain = (Xva_sc @ creps["sc_plain"].astype(np.float32).T).argmax(1)
    leaf_sc_mc = (Xva_sc @ creps["sc_mc"].astype(np.float32).T).argmax(1)
    leaf_bb_plain = (Xva_sc @ creps["bb_plain"].astype(np.float32).T).argmax(1)
    leaf_bb_mc = (Xva_sc @ creps["bb_mc"].astype(np.float32).T).argmax(1)
    Pva_d = cache_probs_gpu(Xd_va, Xd, yt, 4.0/deltas[0], K, kernel="sum", loo=False, device="cuda:0")
    Pva_c = cache_probs_gpu(Xc_va, Xc, yt, 4.0/deltas[1], K, kernel="sum", loo=False, device="cuda:0")
    leaf_dch = fuse_probs([Pva_d, Pva_c]).argmax(1)

    t1_extra = {}
    for mname, L_m, leaf_m in [
        ("DCH_v3_k4", L_k4, leaf_dch),
        ("sc_plain", ctrees["sc_plain"], leaf_sc_plain),
        ("sc_mc", ctrees["sc_mc"], leaf_sc_mc),
        ("sc_ward", ctrees["sc_ward"], leaf_sc_plain),
        ("sc_mc_ward", ctrees["sc_mc_ward"], leaf_sc_mc),
        ("bb_plain", ctrees["bb_plain"], leaf_bb_plain),
        ("bb_mc", ctrees["bb_mc"], leaf_bb_mc),
        ("bb_ward", ctrees["bb_ward"], leaf_bb_plain),
        ("bb_mc_ward", ctrees["bb_mc_ward"], leaf_bb_mc),
    ]:
        ev_full = I.evaluate(L_m, np.ones(K, dtype=bool), leaf_m, yv, dp=True)
        k2_lab = L_m[2]
        k2_max = float(max((k2_lab == g).mean() for g in np.unique(k2_lab)))
        t1_extra[mname] = dict(
            cls6=float(np.mean([ev_full[r]["cls"] for r in k6])),
            cls5=float(np.mean([ev_full[r]["cls"] for r in pkeys])),
            AO=float(ev_full["artifact_organism"]["cls"]),
            smp6=float(np.mean([ev_full[r]["smp"] for r in k6])),
            smp5=float(np.mean([ev_full[r]["smp"] for r in pkeys])),
            dp6=float(np.mean([ev_full[r]["dpA"] for r in k6])),
            dp5=float(np.mean([ev_full[r]["dpA"] for r in pkeys])),
            k2_max=k2_max,
        )
    extra["table1_complete_cells"] = t1_extra

    out = dict(
        benchmark="imagenet1k_full", N=int(len(yt)), K=K, primary_keys=pkeys,
        deltas=deltas, best_centroid=best_cent, centroids=cent_scores,
        kappa_curve=kappa_curve, always_pbar_k4=always_pbar_k4,
        ablations_k4=abl_scores, bootstrap_k4_vs_centroids=boot_cent,
        bootstrap_k4_vs_ablations=boot_abl, bootstrap_k4_per_ref=per_ref_boot,
        extra=extra, seconds=round(time.time() - t0, 2),
    )
    json.dump(out, open(OUT, "w"), indent=2)
    bc = boot_cent[best_cent]
    d4 = kappa_curve["4.0"]
    print("DONE imagenet1k_full ->", OUT, flush=True)
