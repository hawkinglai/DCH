"""8-GPU sharded exact fp32 iNaturalist21 FULL (N=2,686,843, K=1,103):
  - Frozen Dgap kappa=4 on full 2.68M LOO (BOTH sum and mean kernels in ONE pass!)
  - Full kappa curve [2,3,4,6,8,10,16,24] on val100k queries against full 2.68M bank in ONE pass
  - All 10 A2-fixed centroids on full 2.68M bank + ablations + 1000-draw joint bootstrap + Holm-10.
Usage:
  python fast8gpu_inat_full.py deltas
  python fast8gpu_inat_full.py shard SHARD_ID NUM_SHARDS GPU_ID
  python fast8gpu_inat_full.py val_curve GPU_ID
  python fast8gpu_inat_full.py assemble NUM_SHARDS
"""
import sys, os, json, time, numpy as np, torch
from scipy.sparse import csr_matrix

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results/exp1/inat21_full.json"
TMP = os.environ["DCH_WORK"] + "/v3_runs/results/exp1/_tmp_inat"
os.makedirs(TMP, exist_ok=True)
sys.path.insert(0, FROZEN)

from dch_v3.core import compute_delta_s, compute_residual, scale_residual, build_active_tree
from dch_v3 import all_centroid_trees, eval_refs, joint_class_bootstrap, holm_bonferroni

D = os.environ["DCH_DATA"]
W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"
K = 1103
KAPPAS = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 16.0, 24.0]
cmd = sys.argv[1]


def accum_suffstats(P_chunk, K):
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
    return Qsum, n, P_chunk.sum(axis=0)


def tree_from_stats(Qsum, n, pi_sum, null="QI-micro", scaling="row-L2", linkage_method="average", bb_plain=None):
    pi = pi_sum / pi_sum.sum()
    R, Q, ipf_info = compute_residual(Qsum, n, pi, null=null)
    Rh, sc_info = scale_residual(R, scaling=scaling, active_mask=(n > 0))
    L, tr_info = build_active_tree(Rh, n, Q, centroids_bb_plain=bb_plain, linkage_method=linkage_method)
    return L, dict(ipf=ipf_info, scaling=sc_info, tree=tr_info)


if cmd == "deltas":
    Xd = np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")
    Xc = np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")
    Xd_v = np.load(f"{D}/representations/dinov2/inat21_val.npy")
    Xc_v = np.load(f"{D}/representations/clipvitL14/inat21_val.npy")
    d_loo = [compute_delta_s(Xd, Xd, loo=True, device="cuda:7"), compute_delta_s(Xc, Xc, loo=True, device="cuda:7")]
    d_val = [compute_delta_s(Xd_v, Xd, loo=False, device="cuda:7"), compute_delta_s(Xc_v, Xc, loo=False, device="cuda:7")]
    json.dump(dict(deltas_loo=d_loo, deltas_val=d_val), open(f"{TMP}/deltas.json", "w"))
    print("INAT DELTAS:", d_loo, d_val, flush=True)

elif cmd == "shard":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sid, nsh, gpu = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    dev = f"cuda:{gpu}"
    t0 = time.time()
    deltas = json.load(open(f"{TMP}/deltas.json"))["deltas_loo"]
    yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
    N = len(yt)
    a = (N * sid) // nsh
    b = (N * (sid + 1)) // nsh
    cls_counts = np.bincount(yt, minlength=K).astype(np.float64)
    cls_counts_t = torch.from_numpy(cls_counts).to(dev)
    ym_t = torch.from_numpy(yt).to(dev)

    # Load both backbones (~24.7GB VRAM total out of 50.9GB)
    Fms = []
    for bb in ("dinov2", "clipvitL14"):
        X = np.load(f"{D}/representations/{bb}/inat21_train.npy", mmap_mode="r")
        Fm = torch.empty(X.shape, dtype=torch.float32, device=dev)
        for s in range(0, N, 65536):
            Fm[s:s+65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X[s:s+65536], np.float32, copy=True)).to(dev), dim=1)
        Fms.append(Fm)
    print(f"inat shard {sid} (gpu {gpu}): loaded both backbones [{time.time()-t0:.1f}s]", flush=True)

    Qsums = {"sum": np.zeros((K, K), np.float64), "mean": np.zeros((K, K), np.float64)}
    ns = {"sum": np.zeros(K, np.float64), "mean": np.zeros(K, np.float64)}
    pis = {"sum": np.zeros(K, np.float64), "mean": np.zeros(K, np.float64)}
    gammas = [4.0 / d for d in deltas]

    block = 512
    m_chunk = 32768
    with torch.no_grad():
        for qs in range(a, b, block):
            qe = min(qs + block, b)
            B = qe - qs
            Ps_sum = []
            Ps_mean = []
            for Fm, g in zip(Fms, gammas):
                Fq = Fm[qs:qe]
                rmax = torch.full((B, 1), -float("inf"), dtype=torch.float64, device=dev)
                Z = torch.zeros((B, K), dtype=torch.float64, device=dev)
                for ms in range(0, N, m_chunk):
                    me = min(ms + m_chunk, N)
                    S = (Fq @ Fm[ms:me].T).to(torch.float64)
                    lo = max(qs, ms); hi = min(qe, me)
                    if lo < hi:
                        idx = torch.arange(lo, hi, device=dev)
                        S[idx - qs, idx - ms] = -float("inf")
                    cm = S.max(dim=1, keepdim=True).values
                    nm = torch.maximum(rmax, cm)
                    Z *= torch.where(torch.isfinite(rmax), torch.exp(g * (rmax - nm)), torch.zeros_like(rmax))
                    Z.scatter_add_(1, ym_t[ms:me].unsqueeze(0).expand(B, -1), torch.exp(g * (S - nm)))
                    rmax = nm
                Ps_sum.append((Z / Z.sum(dim=1, keepdim=True)).cpu().numpy())
                denom = cls_counts_t.unsqueeze(0).expand(B, -1).clone()
                denom[torch.arange(B, device=dev), ym_t[qs:qe]] -= 1.0
                Zm = Z / torch.clamp(denom, min=1.0)
                Ps_mean.append((Zm / Zm.sum(dim=1, keepdim=True)).cpu().numpy())
            for kk, pair in (("sum", Ps_sum), ("mean", Ps_mean)):
                Pf = 0.5 * (pair[0] + pair[1])
                Pf /= Pf.sum(axis=1, keepdims=True)
                qs_b, n_b, pi_b = accum_suffstats(Pf, K)
                Qsums[kk] += qs_b; ns[kk] += n_b; pis[kk] += pi_b
            if ((qs - a) // block) % 100 == 0:
                print(f"inat shard {sid} (gpu {gpu}): {qe-a}/{b-a} [{time.time()-t0:.1f}s]", flush=True)

    np.savez(f"{TMP}/shard_{sid}of{nsh}.npz",
             Q_sum=Qsums["sum"], n_sum=ns["sum"], pi_sum=pis["sum"],
             Q_mean=Qsums["mean"], n_mean=ns["mean"], pi_mean=pis["mean"])
    print(f"DONE inat shard {sid}/{nsh} (gpu {gpu}) in {time.time()-t0:.1f}s", flush=True)

elif cmd == "val_curve":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = int(sys.argv[2])
    dev = f"cuda:{gpu}"
    t0 = time.time()
    deltas = json.load(open(f"{TMP}/deltas.json"))["deltas_val"]
    yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
    N = len(yt)
    cls_counts_t = torch.from_numpy(np.bincount(yt, minlength=K).astype(np.float64)).to(dev)
    ym_t = torch.from_numpy(yt).to(dev)

    Fms, Fqs = [], []
    for bb in ("dinov2", "clipvitL14"):
        X = np.load(f"{D}/representations/{bb}/inat21_train.npy", mmap_mode="r")
        Fm = torch.empty(X.shape, dtype=torch.float32, device=dev)
        for s in range(0, N, 65536):
            Fm[s:s+65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X[s:s+65536], np.float32, copy=True)).to(dev), dim=1)
        Fms.append(Fm)
        Xv = np.load(f"{D}/representations/{bb}/inat21_val.npy")
        Fqs.append(torch.nn.functional.normalize(torch.from_numpy(np.array(Xv, np.float32, copy=True)).to(dev), dim=1))
    Nv = len(Fqs[0])
    nk = len(KAPPAS)
    keys = [f"s_{kap}" for kap in KAPPAS] + [f"m_{kap}" for kap in KAPPAS]
    Qsums = {kk: np.zeros((K, K), np.float64) for kk in keys}
    ns = {kk: np.zeros(K, np.float64) for kk in keys}
    pis = {kk: np.zeros(K, np.float64) for kk in keys}
    block = 512; m_chunk = 32768
    with torch.no_grad():
        for qs in range(0, Nv, block):
            qe = min(qs + block, Nv); B = qe - qs
            Ps_s, Ps_m = [], []
            for Fm, Fq_all, ds in zip(Fms, Fqs, deltas):
                Fq = Fq_all[qs:qe]
                rmax = torch.full((B, 1), -float("inf"), dtype=torch.float64, device=dev)
                Zs = [torch.zeros((B, K), dtype=torch.float64, device=dev) for _ in range(nk)]
                gammas = [kap / ds for kap in KAPPAS]
                for ms in range(0, N, m_chunk):
                    me = min(ms + m_chunk, N)
                    S = (Fq @ Fm[ms:me].T).to(torch.float64)
                    cm = S.max(dim=1, keepdim=True).values
                    nm = torch.maximum(rmax, cm)
                    idx_c = ym_t[ms:me].unsqueeze(0).expand(B, -1)
                    d_old = rmax - nm; d_new = S - nm; fin = torch.isfinite(rmax)
                    for ki, g in enumerate(gammas):
                        Zs[ki] *= torch.where(fin, torch.exp(g * d_old), torch.zeros_like(rmax))
                        Zs[ki].scatter_add_(1, idx_c, torch.exp(g * d_new))
                    rmax = nm
                ps_l, pm_l = [], []
                for ki in range(nk):
                    ps_l.append((Zs[ki] / Zs[ki].sum(dim=1, keepdim=True)).cpu().numpy())
                    Zm = Zs[ki] / cls_counts_t.unsqueeze(0)
                    pm_l.append((Zm / Zm.sum(dim=1, keepdim=True)).cpu().numpy())
                Ps_s.append(ps_l); Ps_m.append(pm_l)
            for ki, kap in enumerate(KAPPAS):
                for pfx, arr in (("s", Ps_s), ("m", Ps_m)):
                    Pf = 0.5 * (arr[0][ki] + arr[1][ki]); Pf /= Pf.sum(axis=1, keepdims=True)
                    qs_b, n_b, pi_b = accum_suffstats(Pf, K)
                    kk = f"{pfx}_{kap}"
                    Qsums[kk] += qs_b; ns[kk] += n_b; pis[kk] += pi_b
    np.savez(f"{TMP}/val_curve.npz",
             **{f"Q_{kk}": Qsums[kk] for kk in keys},
             **{f"n_{kk}": ns[kk] for kk in keys},
             **{f"pi_{kk}": pis[kk] for kk in keys})
    print(f"DONE inat val_curve in {time.time()-t0:.1f}s", flush=True)

elif cmd == "assemble":
    t0 = time.time()
    nsh = int(sys.argv[2])
    dj = json.load(open(f"{TMP}/deltas.json"))
    deltas_loo, deltas_val = dj["deltas_loo"], dj["deltas_val"]
    yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
    Xd = np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")
    Xc = np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")
    refs = {lv: dict(leaves=np.arange(K), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False)
            for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
    pkeys = ["order", "class", "phylum"]

    ctrees, creps = all_centroid_trees([Xd, Xc], yt, K)
    cent_names = list(ctrees.keys())
    cent_scores = {m: eval_refs(ctrees[m], refs, pkeys) for m in cent_names}
    best_cent = max(cent_names, key=lambda m: cent_scores[m]["primary"])

    # Merge LOO k=4 shards
    Qs = {"sum": np.zeros((K, K), np.float64), "mean": np.zeros((K, K), np.float64)}
    ns = {"sum": np.zeros(K, np.float64), "mean": np.zeros(K, np.float64)}
    pis = {"sum": np.zeros(K, np.float64), "mean": np.zeros(K, np.float64)}
    for s in range(nsh):
        z = np.load(f"{TMP}/shard_{s}of{nsh}.npz")
        for kk in ("sum", "mean"):
            Qs[kk] += z[f"Q_{kk}"]; ns[kk] += z[f"n_{kk}"]; pis[kk] += z[f"pi_{kk}"]
    assert int(ns["sum"].sum()) == len(yt)

    emp_sum = float((ns["sum"] == 0).mean())
    kern_used = "mean" if emp_sum > 0.05 else "sum"
    L_k4, inf_k4 = tree_from_stats(Qs[kern_used], ns[kern_used], pis[kern_used], bb_plain=creps["bb_plain"])
    dch_sc = eval_refs(L_k4, refs, pkeys)
    # Also record sum vs mean explicitly
    L_sum, inf_sum = tree_from_stats(Qs["sum"], ns["sum"], pis["sum"], bb_plain=creps["bb_plain"])
    L_mean, inf_mean = tree_from_stats(Qs["mean"], ns["mean"], pis["mean"], bb_plain=creps["bb_plain"])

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
    abl_trees = {m: tree_from_stats(Qs[kern_used], ns[kern_used], pis[kern_used], null=nl, scaling=sc, linkage_method=lk, bb_plain=creps["bb_plain"])[0]
                 for m, (nl, sc, lk) in abl_specs.items()}
    abl_scores = {m: eval_refs(abl_trees[m], refs, pkeys) for m in abl_trees}

    # val100k kappa curve
    zv = np.load(f"{TMP}/val_curve.npz")
    val_curve = {}
    for kap in KAPPAS:
        es = float((zv[f"n_s_{kap}"] == 0).mean())
        pfx = "m" if es > 0.05 else "s"
        Lv, iv = tree_from_stats(zv[f"Q_{pfx}_{kap}"], zv[f"n_{pfx}_{kap}"], zv[f"pi_{pfx}_{kap}"], bb_plain=creps["bb_plain"])
        val_curve[str(kap)] = dict(kappa=kap, gammas=[kap/deltas_val[0], kap/deltas_val[1]], empty_sum_rate=es,
                                   kernel_used=("mean" if pfx == "m" else "sum"), A=iv["tree"]["A"], score=eval_refs(Lv, refs, pkeys))

    boot_cent = {m: joint_class_bootstrap(L_k4, ctrees[m], refs, K, pkeys, B=1000, seed=0) for m in cent_names}
    hb = holm_bonferroni({m: boot_cent[m]["p_raw"] for m in cent_names})
    for m in cent_names:
        boot_cent[m]["p_holm"] = hb[m]
    boot_abl = {m: joint_class_bootstrap(L_k4, abl_trees[m], refs, K, pkeys, B=1000, seed=0)
                for m in ("Global_Prior", "Masked_Prior", "Raw", "Unscaled", "QI_macro", "Log_Lift", "Control_WardRh")}

    out = dict(
        benchmark="inat21_full", N=int(len(yt)), K=K, primary_keys=pkeys,
        deltas_loo=deltas_loo, deltas_val=deltas_val, best_centroid=best_cent,
        centroids=cent_scores,
        dch_loo_k4=dict(score=dch_sc, kernel_used=kern_used, empty_sum_rate=emp_sum, A=inf_k4["tree"]["A"], gammas=[4.0/deltas_loo[0], 4.0/deltas_loo[1]]),
        dch_loo_k4_sum=dict(score=eval_refs(L_sum, refs, pkeys), A=inf_sum["tree"]["A"]),
        dch_loo_k4_mean=dict(score=eval_refs(L_mean, refs, pkeys), A=inf_mean["tree"]["A"]),
        ablations_k4=abl_scores, val100k_kappa_curve=val_curve,
        bootstrap_k4_vs_centroids=boot_cent, bootstrap_k4_vs_ablations=boot_abl,
        seconds=round(time.time() - t0, 2),
    )
    json.dump(out, open(OUT, "w"), indent=2)
    print("DONE inat21_full ->", OUT, flush=True)
