"""Final round GPU pass on the full ImageNet-1K / iNaturalist21 LOO banks (one pass serves F1, F5 and F6).
Same streaming arithmetic, blocks, chunks, shard bounds, frozen deltas and gammas as v4_controls/gpu_stream.py cmd_loo
(which reproduces the frozen v3 kappa=4 shards). Per block it keeps, for each encoder l separately, the sum- and
mean-kernel probabilities P^(l) and their fusion, and writes:
  - per-encoder and fused argmax sufficient statistics for both kernels (F5 single encoder, F6 forced kernel);
  - the fused P of the kernel the frozen switch uses (ImageNet: sum, iNat: mean) as float32 rows (F1 Mean-Prob / L2H);
  - per-encoder argmax counts for the empty-source rate of each encoder.
Single-encoder runs use that encoder's own frozen gamma_l = 4 / Delta_s^(l) (same Delta_s as the fused run).
Usage: python f_stream.py {imnet|inat} SID NSH GPU
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls")
import numpy as np, torch
from common import *
from gpu_stream import CFG, accum, load_gpu, gpu_meta, BBS
set_precision()
INF = float("inf")
OUTR = f"{W}/final_round/stream"


def main(ds, sid, nsh, gpu):
    c = CFG[ds]; K = c["K"]; dev = f"cuda:{gpu}"; t0 = time.time()
    gam = [KAPPA / d for d in c["deltas"]()]
    used = "sum" if ds == "imnet" else "mean"
    yt = c["y"](); N = len(yt); a = (N * sid) // nsh; b = (N * (sid + 1)) // nsh
    cls_counts_t = torch.from_numpy(np.bincount(yt, minlength=K).astype(np.float64)).to(dev)
    ym_t = torch.from_numpy(yt).to(dev)
    Fms = [load_gpu(c["path"](bb), dev) for bb in BBS]
    od = f"{OUTR}/{ds}"; os.makedirs(od, exist_ok=True)
    Pmm = np.lib.format.open_memmap(f"{od}/P_{used}_{sid}of{nsh}.npy", mode="w+", dtype=np.float32, shape=(b - a, K))
    acc = {}

    def add(key, P):
        Q, n, pi, z = accum(P, K)
        if key not in acc:
            acc[key] = [np.zeros((K, K)), np.zeros(K), np.zeros(K), 0]
        A = acc[key]; A[0] += Q; A[1] += n; A[2] += pi; A[3] += z

    block, m_chunk = c["block"], c["m_chunk"]
    with torch.no_grad():
        for qs in range(a, b, block):
            qe = min(qs + block, b); B = qe - qs
            Ps = {"sum": [], "mean": []}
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
                denom = cls_counts_t.unsqueeze(0).expand(B, -1).clone()
                denom[torch.arange(B, device=dev), ym_t[qs:qe]] -= 1.0
                Zm = Z / torch.clamp(denom, min=1.0)
                Ps["mean"].append((Zm / Zm.sum(dim=1, keepdim=True)).cpu().numpy())
            for k in ("sum", "mean"):
                p = 0.5 * (Ps[k][0] + Ps[k][1]); p /= p.sum(axis=1, keepdims=True)
                add(f"fused_{k}", p)
                if k == used:
                    Pmm[qs - a:qe - a] = p.astype(np.float32)
                for l, bb in enumerate(BBS):
                    add(f"{bb}_{k}", Ps[k][l])
            if ((qs - a) // block) % 200 == 0:
                print(f"{ds} shard {sid}: {qe - a}/{b - a} [{time.time() - t0:.1f}s]", flush=True)
    Pmm.flush(); del Pmm
    arrs = {}
    for key, (Q, n, pi, z) in acc.items():
        arrs[f"Q_{key}"] = Q; arrs[f"n_{key}"] = n; arrs[f"pi_{key}"] = pi; arrs[f"zero_res_{key}"] = np.array(z)
    arrs["a"] = np.array(a); arrs["b"] = np.array(b)
    np.savez(f"{od}/stats_{sid}of{nsh}.npz", **arrs)
    json.dump(dict(ds=ds, sid=sid, nsh=nsh, gammas=gam, used=used, t_total_s=time.time() - t0, **gpu_meta(dev)), open(f"{od}/timing_{sid}of{nsh}.json", "w"), default=float)
    print(f"DONE {ds} shard {sid}/{nsh} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
