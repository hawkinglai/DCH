"""GPU streaming passes for the v4 controls. Exact fp32 matmuls (TF32 and reduced-precision reductions off), float64
online max-shifted accumulation. Block and chunk sizes, shard counts and fusion order copy the frozen v3 full-bank
scripts (v3_runs/fast8gpu_imnet_full.py, fast8gpu_inat_full.py), so a clean pass must reproduce their kappa=4 shards.

Usage:
  python gpu_stream.py check                                # free memory per GPU (nvidia-smi is unavailable)
  python gpu_stream.py deltas {imnet|inat} GPU              # timed recomputation of Delta_s, compared to the frozen values
  python gpu_stream.py loo {imnet|inat} {clean|extras} SID NSH GPU
  python gpu_stream.py oofdeltas GPU                        # ImageNet 5-fold: Delta_s per fold (bank = other four folds)
  python gpu_stream.py oof SID NSH GPU                      # ImageNet 5-fold out-of-fold kappa=4 cache top-1
  python gpu_stream.py val GPU                              # ImageNet 50k validation kappa=4 cache P (bank = full train)
"""
import sys, os, json, time
import numpy as np
from common import *
import torch
from scipy.sparse import csr_matrix

set_precision()
INF = float("inf")
BBS = ("dinov2", "clipvitL14")
CFG = dict(
    imnet=dict(K=1000, block=1024, m_chunk=65536, path=lambda bb: f"{D}/representations/{bb}/imagenet_train.npy",
               deltas=lambda: json.load(open(f"{TMP_IMNET}/deltas.json"))["deltas"], y=lambda: imnet_labels()[0],
               kernels=("sum",)),
    inat=dict(K=1103, block=512, m_chunk=32768, path=lambda bb: f"{D}/representations/{bb}/inat21_train.npy",
              deltas=lambda: json.load(open(f"{TMP_INAT}/deltas.json"))["deltas_loo"],
              y=lambda: np.load(f"{W2}/inat_yt.npy").astype(np.int64), kernels=("sum", "mean")),
)


def accum(P, K, hard=None):
    """fast8gpu accum_suffstats verbatim, plus an optional given source assignment (hard = y masks the true label)."""
    B = len(P)
    if hard is None:
        hard = P.argmax(axis=1)
    n = np.bincount(hard, minlength=K).astype(np.float64)
    q = P.copy()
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
    return Qsum, n, P.sum(axis=0), int((~valid).sum())


def load_gpu(path, dev):
    X = np.load(path, mmap_mode="r")
    Fm = torch.empty(X.shape, dtype=torch.float32, device=dev)
    for s in range(0, len(X), 65536):
        Fm[s:s + 65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X[s:s + 65536], np.float32, copy=True)).to(dev), dim=1)
    return Fm


def gpu_meta(dev):
    return dict(device=dev, name=torch.cuda.get_device_name(dev),
                peak_vram_allocated_gib=torch.cuda.max_memory_allocated(dev) / 2**30,
                peak_vram_reserved_gib=torch.cuda.max_memory_reserved(dev) / 2**30,
                peak_host_rss_gib=peak_host_rss_gib())


def cmd_check():
    out = {}
    for i in range(torch.cuda.device_count()):
        f, t = torch.cuda.mem_get_info(i)
        out[i] = dict(free_gib=f / 2**30, total_gib=t / 2**30)
    print(json.dumps(out))


def cmd_deltas(ds, gpu):
    from dch_v3.core import compute_delta_s
    c = CFG[ds]; dev = f"cuda:{gpu}"
    frozen = c["deltas"](); rec = dict(ds=ds, frozen=frozen, recomputed=[], seconds=[])
    for bb in BBS:
        X = np.load(c["path"](bb), mmap_mode="r")
        torch.cuda.synchronize(dev); t = time.time()
        d = compute_delta_s(X, X, loo=True, device=dev)
        torch.cuda.synchronize(dev); rec["seconds"].append(time.time() - t); rec["recomputed"].append(d)
    rec["equal_to_frozen"] = [bool(a == b) for a, b in zip(rec["recomputed"], frozen)]
    rec["max_abs_diff"] = float(max(abs(a - b) for a, b in zip(rec["recomputed"], frozen)))
    rec.update(gpu_meta(dev))
    dump(rec, f"{WORK}/{ds}_deltas_timing.json"); print("DELTAS", json.dumps(rec), flush=True)


def cmd_loo(ds, mode, sid, nsh, gpu):
    c = CFG[ds]; K = c["K"]; dev = f"cuda:{gpu}"; kernels = c["kernels"]; extras = (mode == "extras")
    t0 = time.time()
    gam = [KAPPA / d for d in c["deltas"]()]
    yt = c["y"](); N = len(yt); a = (N * sid) // nsh; b = (N * (sid + 1)) // nsh
    cls_counts_t = torch.from_numpy(np.bincount(yt, minlength=K).astype(np.float64)).to(dev)
    ym_t = torch.from_numpy(yt).to(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    Fms = [load_gpu(c["path"](bb), dev) for bb in BBS]
    torch.cuda.synchronize(dev); t_load = time.time() - t0
    acc = {}

    def add(key, P, hard=None):
        Q, n, pi, z = accum(P, K, hard)
        if key not in acc:
            acc[key] = [np.zeros((K, K)), np.zeros(K), np.zeros(K), 0]
        A = acc[key]; A[0] += Q; A[1] += n; A[2] += pi; A[3] += z

    nb = b - a
    top1 = {k: np.empty(nb, np.int16) for k in kernels}
    ptrue = {k: np.empty(nb, np.float64) for k in kernels}
    ptop = {k: np.empty(nb, np.float64) for k in kernels}
    W_y = np.zeros((K, K))
    t_stream = t_std = t_extra = 0.0
    block, m_chunk = c["block"], c["m_chunk"]
    with torch.no_grad():
        for qs in range(a, b, block):
            ts = time.time()
            qe = min(qs + block, b); B = qe - qs
            Ps = {k: [] for k in kernels}
            for Fm, g in zip(Fms, gam):
                Fq = Fm[qs:qe]
                rmax = torch.full((B, 1), -INF, dtype=torch.float64, device=dev)
                Z = torch.zeros((B, K), dtype=torch.float64, device=dev)
                for ms in range(0, N, m_chunk):
                    me = min(ms + m_chunk, N)
                    S = (Fq @ Fm[ms:me].T).to(torch.float64)
                    lo = max(qs, ms); hi = min(qe, me)
                    if lo < hi:
                        idx = torch.arange(lo, hi, device=dev)
                        S[idx - qs, idx - ms] = -INF
                    cm = S.max(dim=1, keepdim=True).values
                    nm = torch.maximum(rmax, cm)
                    Z *= torch.where(torch.isfinite(rmax), torch.exp(g * (rmax - nm)), torch.zeros_like(rmax))
                    Z.scatter_add_(1, ym_t[ms:me].unsqueeze(0).expand(B, -1), torch.exp(g * (S - nm)))
                    rmax = nm
                Ps["sum"].append((Z / Z.sum(dim=1, keepdim=True)).cpu().numpy())
                if "mean" in kernels:
                    denom = cls_counts_t.unsqueeze(0).expand(B, -1).clone()
                    denom[torch.arange(B, device=dev), ym_t[qs:qe]] -= 1.0
                    Zm = Z / torch.clamp(denom, min=1.0)
                    Ps["mean"].append((Zm / Zm.sum(dim=1, keepdim=True)).cpu().numpy())
            Pf = {}
            for k in kernels:
                p = 0.5 * (Ps[k][0] + Ps[k][1]); p /= p.sum(axis=1, keepdims=True); Pf[k] = p
            t1 = time.time(); t_stream += t1 - ts
            for k in kernels:
                add(f"{k}_argmax", Pf[k])
            t2 = time.time(); t_std += t2 - t1
            if extras:
                yb = yt[qs:qe]; r = np.arange(B)
                for k in kernels:
                    add(f"{k}_true", Pf[k], hard=yb)
                    top1[k][qs - a:qe - a] = Pf[k].argmax(axis=1)
                    ptrue[k][qs - a:qe - a] = Pf[k][r, yb]
                    ptop[k][qs - a:qe - a] = Pf[k].max(axis=1)
                if ds == "imnet":
                    M = csr_matrix((np.ones(B), (yb, r)), shape=(K, B))
                    W_y += np.asarray(M @ Pf["sum"])
                t_extra += time.time() - t2
            if ((qs - a) // block) % 100 == 0:
                print(f"{ds} loo {mode} shard {sid}: {qe - a}/{nb} [{time.time() - t0:.1f}s]", flush=True)
    od = f"{WORK}/{ds}_loo_{mode}"; os.makedirs(od, exist_ok=True)
    arrs = {}
    for key, (Q, n, pi, z) in acc.items():
        arrs[f"Q_{key}"] = Q; arrs[f"n_{key}"] = n; arrs[f"pi_{key}"] = pi; arrs[f"zero_res_{key}"] = np.array(z)
    if extras:
        for k in kernels:
            arrs[f"top1_{k}"] = top1[k]; arrs[f"ptrue_{k}"] = ptrue[k]; arrs[f"ptop_{k}"] = ptop[k]
        if ds == "imnet":
            arrs["W_y"] = W_y
    arrs["a"] = np.array(a); arrs["b"] = np.array(b)
    np.savez(f"{od}/shard_{sid}of{nsh}.npz", **arrs)
    tim = dict(ds=ds, mode=mode, sid=sid, nsh=nsh, N=N, a=a, b=b, block=block, m_chunk=m_chunk, gammas=gam,
               t_load_features_s=t_load, t_stream_P_s=t_stream, t_suffstats_standard_s=t_std, t_extras_s=t_extra,
               t_total_s=time.time() - t0, **gpu_meta(dev))
    dump(tim, f"{od}/timing_{sid}of{nsh}.json")
    print(f"DONE {ds} loo {mode} shard {sid}/{nsh} {time.time() - t0:.1f}s", flush=True)


def oof_folds():
    yt, _ = imnet_labels()
    p = f"{WORK}/imnet_fid.npy"
    if os.path.exists(p):
        fid = np.load(p)
    else:
        from pcfh_split import folds
        fid = np.full(len(yt), -1, np.int64)
        for f, h in enumerate(folds(yt)):
            fid[np.asarray(h)] = f
        assert (fid >= 0).all()
        np.save(p, fid)
    return yt, fid


def cmd_oofdeltas(gpu):
    dev = f"cuda:{gpu}"; yt, fid = oof_folds(); N = len(yt)
    rec = dict(rule="Delta_s = median over 20000 calibration queries (rng seed 0) of the held-out fold of (max - mean) cosine to the bank of the other four folds",
               deltas={}, seconds={})
    fid_t = torch.from_numpy(fid).to(dev)
    with torch.no_grad():
        for bb in BBS:
            torch.cuda.reset_peak_memory_stats(dev)
            Fm = load_gpu(CFG["imnet"]["path"](bb), dev)
            m_all = Fm.sum(dim=0, dtype=torch.float64)
            rec["deltas"][bb] = []; rec["seconds"][bb] = []
            for f in range(5):
                t = time.time()
                fidx = np.flatnonzero(fid == f)
                m_f = Fm[torch.from_numpy(fidx).to(dev)].sum(dim=0, dtype=torch.float64)
                nbank = N - len(fidx)
                rng = np.random.default_rng(0)
                q_idx = fidx[np.sort(rng.choice(len(fidx), size=20000, replace=False))]
                cmask = (fid_t == f)
                gaps = np.empty(len(q_idx))
                for s in range(0, len(q_idx), 2048):
                    bi = q_idx[s:s + 2048]
                    Fq = Fm[torch.from_numpy(bi).to(dev)]
                    row_mean = ((Fq.to(torch.float64) @ (m_all - m_f)) / float(nbank)).cpu().numpy()
                    row_max = torch.full((len(bi),), -1e9, dtype=torch.float32, device=dev)
                    for ms in range(0, N, 65536):
                        me = min(ms + 65536, N)
                        S = Fq @ Fm[ms:me].T
                        S.masked_fill_(cmask[ms:me].unsqueeze(0), -INF)
                        row_max = torch.maximum(row_max, S.max(dim=1).values)
                    gaps[s:s + len(bi)] = row_max.cpu().numpy().astype(np.float64) - row_mean
                rec["deltas"][bb].append(float(np.median(gaps))); rec["seconds"][bb].append(time.time() - t)
            del Fm; torch.cuda.empty_cache()
    rec.update(gpu_meta(dev))
    dump(rec, f"{WORK}/imnet_oof_deltas.json"); print("OOFDELTAS", json.dumps(rec["deltas"]), flush=True)


def cmd_oof(sid, nsh, gpu):
    dev = f"cuda:{gpu}"; K = 1000; t0 = time.time()
    yt, fid = oof_folds(); N = len(yt)
    dl = json.load(open(f"{WORK}/imnet_oof_deltas.json"))["deltas"]
    torch.zeros(1, device=dev)  # create the context before resetting peak statistics
    torch.cuda.reset_peak_memory_stats(dev)
    Fms = [load_gpu(CFG["imnet"]["path"](bb), dev) for bb in BBS]
    ym_t = torch.from_numpy(yt).to(dev); fid_t = torch.from_numpy(fid).to(dev)
    t_load = time.time() - t0
    idx_all, pred_all, ptop_all, ptrue_all = [], [], [], []
    with torch.no_grad():
        for f in range(5):
            fidx = np.flatnonzero(fid == f); L = len(fidx)
            q = fidx[(L * sid) // nsh:(L * (sid + 1)) // nsh]
            gam = [KAPPA / dl[bb][f] for bb in BBS]
            cmask = (fid_t == f)
            for s in range(0, len(q), 1024):
                bi = q[s:s + 1024]; B = len(bi); bi_t = torch.from_numpy(bi).to(dev)
                Ps = []
                for Fm, g in zip(Fms, gam):
                    Fq = Fm[bi_t]
                    rmax = torch.full((B, 1), -INF, dtype=torch.float64, device=dev)
                    Z = torch.zeros((B, K), dtype=torch.float64, device=dev)
                    for ms in range(0, N, 65536):
                        me = min(ms + 65536, N)
                        S = (Fq @ Fm[ms:me].T).to(torch.float64)
                        S.masked_fill_(cmask[ms:me].unsqueeze(0), -INF)
                        cm = S.max(dim=1, keepdim=True).values
                        nm = torch.maximum(rmax, cm)
                        Z *= torch.where(torch.isfinite(rmax), torch.exp(g * (rmax - nm)), torch.zeros_like(rmax))
                        Z.scatter_add_(1, ym_t[ms:me].unsqueeze(0).expand(B, -1), torch.nan_to_num(torch.exp(g * (S - nm)), nan=0.0))
                        rmax = nm
                    assert bool(torch.isfinite(rmax).all())
                    Ps.append((Z / Z.sum(dim=1, keepdim=True)).cpu().numpy())
                p = 0.5 * (Ps[0] + Ps[1]); p /= p.sum(axis=1, keepdims=True)
                idx_all.append(bi); pred_all.append(p.argmax(axis=1).astype(np.int16))
                ptop_all.append(p.max(axis=1)); ptrue_all.append(p[np.arange(B), yt[bi]])
            print(f"oof shard {sid}: fold {f} done [{time.time() - t0:.1f}s]", flush=True)
    od = f"{WORK}/imnet_oof"; os.makedirs(od, exist_ok=True)
    np.savez(f"{od}/shard_{sid}of{nsh}.npz", idx=np.concatenate(idx_all), pred=np.concatenate(pred_all),
             ptop=np.concatenate(ptop_all), ptrue=np.concatenate(ptrue_all))
    dump(dict(sid=sid, nsh=nsh, t_load_features_s=t_load, t_total_s=time.time() - t0, **gpu_meta(dev)), f"{od}/timing_{sid}of{nsh}.json")
    print(f"DONE oof shard {sid}/{nsh} {time.time() - t0:.1f}s", flush=True)


def cmd_val(gpu):
    from dch_v3.core import cache_probs_gpu, fuse_probs
    dev = f"cuda:{gpu}"; K = 1000; t0 = time.time()
    yt, yv = imnet_labels(); dl = CFG["imnet"]["deltas"]()
    torch.zeros(1, device=dev)
    torch.cuda.reset_peak_memory_stats(dev)
    Ps = []
    for bb, d in zip(BBS, dl):
        Xtr = np.load(f"{D}/representations/{bb}/imagenet_train.npy", mmap_mode="r")
        Xva = np.load(f"{D}/representations/{bb}/imagenet_val.npy")
        Ps.append(cache_probs_gpu(Xva, Xtr, yt, KAPPA / d, K, kernel="sum", loo=False, device=dev))
    P = fuse_probs(Ps)
    np.save(f"{WORK}/imnet_val_P_k4.npy", P)
    top1 = P.argmax(axis=1)
    rec = dict(N_val=len(yv), val_top1_acc=float((top1 == yv).mean()), seconds=time.time() - t0, **gpu_meta(dev))
    dump(rec, f"{WORK}/imnet_val_P_k4.json"); print("VAL", json.dumps(rec), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        cmd_check()
    elif cmd == "deltas":
        cmd_deltas(sys.argv[2], int(sys.argv[3]))
    elif cmd == "loo":
        cmd_loo(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    elif cmd == "oofdeltas":
        cmd_oofdeltas(int(sys.argv[2]))
    elif cmd == "oof":
        cmd_oof(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "val":
        cmd_val(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
