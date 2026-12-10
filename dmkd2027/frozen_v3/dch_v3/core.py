"""Core DCH v3 algorithm — strictly frozen before touching confirmation benchmarks.

All GPU matmuls enforce pure fp32 (allow_tf32=False) for exact reproducibility.
Implements:
  - Dgap scale-invariant sharpness: gamma_l = kappa / Delta_s^(l), kappa = 4.0
  - Unified softened-probe rule: tau = Delta_z / kappa, kappa = 4.0
  - Composite empty-source switch: sum kernel if Empty(sum) <= 0.05 else mean kernel (P_bar)
  - QI-micro quasi-independence IPF with explicit convergence & non-existence flags
  - Row-L2 residual scaling with graceful handling of zero-residual rows & active sources
  - Active-source UPGMA tree with 3-stage empty-class host inheritance (Rh -> Q -> bb_plain centroid)
"""
from __future__ import annotations
import numpy as np
import torch
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.sparse import csr_matrix

FROZEN_CONFIG = dict(
    version="v3-frozen-prereg",
    sharpness_rule="Dgap: gamma_l = kappa / Delta_s^(l)",
    kappa=4.0,
    cal_max_queries=20000,
    cal_seed=0,
    switch_threshold=0.05,
    fusion="equal_mean_renorm",
    null="QI-micro",
    scaling="row-L2",
    linkage="average",
    tree="active_source_plus_host_inheritance",
    host_fallbacks=("Rh_max_incoming", "Q_max_incoming", "bb_plain_centroid_cosine"),
    ipf_tol=1e-10,
    ipf_maxit=200,
    argmax_tiebreak="smallest_index",
    probe_rule="tau = Delta_z / kappa (kappa=4.0)",
    bootstrap_B=1000,
    bootstrap_seed=0,
)


def _enforce_fp32():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def row_l2(X: np.ndarray, dtype=np.float64) -> np.ndarray:
    arr = np.asarray(X, dtype=dtype)
    nrm = np.linalg.norm(arr, axis=1, keepdims=True)
    if np.any(nrm <= 0):
        raise ValueError(f"Zero-norm feature rows detected: {int((nrm <= 0).sum())}")
    return arr / nrm


@torch.no_grad()
def compute_delta_s(
    Xq: np.ndarray,
    Xm: np.ndarray,
    loo: bool = False,
    cal_n: int = 20000,
    seed: int = 0,
    device: str = "cuda",
    block: int = 2048,
) -> float:
    """Exact median_i (max_{m != i} s_im - mean_{m != i} s_im) over calibration queries.

    If Nq <= cal_n, uses ALL queries. Otherwise draws cal_n queries uniformly without
    replacement using np.random.default_rng(seed) (sorted indices). Compares against
    ALL memory items (excluding self when loo=True).
    """
    _enforce_fp32()
    use_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    Nq, Nm = len(Xq), len(Xm)
    if loo:
        assert Nq == Nm, "loo=True requires Xq and Xm of equal length"
    if Nq <= cal_n:
        q_idx = np.arange(Nq, dtype=np.int64)
    else:
        rng = np.random.default_rng(seed)
        q_idx = np.sort(rng.choice(Nq, size=cal_n, replace=False))

    # Row-L2 normalize memory in chunks on target device
    Fm = torch.empty((Nm, Xm.shape[1]), dtype=torch.float32, device=use_dev)
    for s in range(0, Nm, 65536):
        chunk = torch.from_numpy(np.array(Xm[s : s + 65536], dtype=np.float32, copy=True)).to(use_dev)
        Fm[s : s + len(chunk)] = torch.nn.functional.normalize(chunk, p=2, dim=1)
    # Exact global sum of normalized memory vectors for O(d) exact row means
    m_sum = Fm.sum(dim=0, dtype=torch.float64)

    gaps = np.empty(len(q_idx), dtype=np.float64)
    for start in range(0, len(q_idx), block):
        b_idx = q_idx[start : start + block]
        Fq = torch.from_numpy(np.array(Xq[b_idx], dtype=np.float32, copy=True)).to(use_dev)
        Fq = torch.nn.functional.normalize(Fq, p=2, dim=1)
        # Exact mean over memory excluding self (if loo)
        dot_sum = (Fq.to(torch.float64) @ m_sum).cpu().numpy()
        if loo:
            # self cosine is 1.0 since both normalized
            row_mean = (dot_sum - 1.0) / float(Nm - 1)
        else:
            row_mean = dot_sum / float(Nm)

        # Exact max over memory in chunks to keep VRAM bounded
        row_max = torch.full((len(b_idx),), -1e9, dtype=torch.float32, device=use_dev)
        m_chunk = 65536 if Nm > 65536 else Nm
        for ms in range(0, Nm, m_chunk):
            me = min(ms + m_chunk, Nm)
            S = Fq @ Fm[ms:me].T  # (B, me-ms)
            if loo:
                # Mask self entries inside [ms, me)
                mask = (b_idx >= ms) & (b_idx < me)
                if np.any(mask):
                    r_loc = torch.from_numpy(np.flatnonzero(mask)).to(use_dev)
                    c_loc = torch.from_numpy(b_idx[mask] - ms).to(use_dev)
                    S[r_loc, c_loc] = -float("inf")
            row_max = torch.maximum(row_max, S.max(dim=1).values)
        gaps[start : start + len(b_idx)] = row_max.cpu().numpy().astype(np.float64) - row_mean

    return float(np.median(gaps))


@torch.no_grad()
def cache_probs_gpu(
    Xq: np.ndarray,
    Xm: np.ndarray,
    ym: np.ndarray,
    gamma: float,
    K: int,
    kernel: str = "sum",
    loo: bool = False,
    device: str = "cuda",
    block: int = 1024,
) -> np.ndarray:
    """Exact max-shifted cache probability table P (Nq x K, float32) in pure fp32.

    Supports kernel="sum" and kernel="mean" (P_bar).
    Uses tiled streaming over memory so even N=409k runs in seconds without OOM.
    """
    _enforce_fp32()
    assert kernel in ("sum", "mean"), f"Unknown kernel: {kernel}"
    use_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    Nq, Nm = len(Xq), len(Xm)
    ym = np.asarray(ym, dtype=np.int64)
    assert len(ym) == Nm
    if loo:
        assert Nq == Nm

    # Load and normalize memory on GPU
    Fm = torch.empty((Nm, Xm.shape[1]), dtype=torch.float32, device=use_dev)
    for s in range(0, Nm, 65536):
        chunk = torch.from_numpy(np.array(Xm[s : s + 65536], dtype=np.float32, copy=True)).to(use_dev)
        Fm[s : s + len(chunk)] = torch.nn.functional.normalize(chunk, p=2, dim=1)
    ym_t = torch.from_numpy(ym).to(use_dev)
    cls_counts = np.bincount(ym, minlength=K).astype(np.float64)
    cls_counts_t = torch.from_numpy(cls_counts).to(use_dev)

    P = np.zeros((Nq, K), dtype=np.float32)
    m_chunk = 65536 if Nm > 65536 else Nm

    for qs in range(0, Nq, block):
        qe = min(qs + block, Nq)
        B = qe - qs
        Fq = torch.from_numpy(np.array(Xq[qs:qe], dtype=np.float32, copy=True)).to(use_dev)
        Fq = torch.nn.functional.normalize(Fq, p=2, dim=1)

        # Online log-sum-exp / shifted accumulation per class across memory chunks
        running_max = torch.full((B, 1), -float("inf"), dtype=torch.float64, device=use_dev)
        Z = torch.zeros((B, K), dtype=torch.float64, device=use_dev)

        for ms in range(0, Nm, m_chunk):
            me = min(ms + m_chunk, Nm)
            S = (Fq @ Fm[ms:me].T).to(torch.float64)
            if loo:
                # intersection of [qs, qe) and [ms, me)
                lo = max(qs, ms)
                hi = min(qe, me)
                if lo < hi:
                    idx = torch.arange(lo, hi, device=use_dev)
                    S[idx - qs, idx - ms] = -float("inf")
            c_max = S.max(dim=1, keepdim=True).values
            new_max = torch.maximum(running_max, c_max)
            # Rescale previous Z when max increases
            scale_old = torch.where(
                torch.isfinite(running_max),
                torch.exp(gamma * (running_max - new_max)),
                torch.zeros_like(running_max),
            )
            Z *= scale_old
            W = torch.exp(gamma * (S - new_max))
            # Accumulate W by class index ym_t[ms:me]
            idx_c = ym_t[ms:me].unsqueeze(0).expand(B, -1)
            Z.scatter_add_(1, idx_c, W)
            running_max = new_max

        if not torch.all(torch.isfinite(running_max)):
            raise FloatingPointError(f"Row without memory neighbors in query block [{qs}, {qe})")

        if kernel == "mean":
            denom = cls_counts_t.unsqueeze(0).expand(B, -1).clone()
            if loo:
                # Subtract 1 from each query own class count
                qy = ym_t[qs:qe]
                denom[torch.arange(B, device=use_dev), qy] -= 1.0
            Z = torch.where(denom > 0, Z / torch.clamp(denom, min=1.0), torch.zeros_like(Z))

        tot = Z.sum(dim=1, keepdim=True)
        if not torch.all(tot > 0):
            raise FloatingPointError(f"Zero total probability mass in query block [{qs}, {qe})")
        P[qs:qe] = (Z / tot).to(torch.float32).cpu().numpy()

    return P


def fuse_probs(Ps: list[np.ndarray]) -> np.ndarray:
    """Equal-weight arithmetic probability fusion with row renormalization."""
    acc = np.zeros_like(Ps[0], dtype=np.float64)
    for P in Ps:
        acc += np.asarray(P, dtype=np.float64)
    acc /= float(len(Ps))
    tot = acc.sum(axis=1, keepdims=True)
    if np.any(tot <= 0):
        raise FloatingPointError("Zero row sum in fused probabilities")
    return (acc / tot).astype(np.float32)


def suffstats(P: np.ndarray, K: int, hard: np.ndarray | None = None):
    """Reassignment sufficient statistics with explicit zero-residual-row handling.

    Rows with zero off-diagonal residual (1 - P_{i, hard_i} <= 0) are excluded from the
    source residual average rather than clamped, and counted in info["zero_res_rows"].
    """
    P64 = np.asarray(P, dtype=np.float64)
    N = len(P64)
    if hard is None:
        hard = P64.argmax(axis=1)  # numpy argmax breaks ties by smallest index
    else:
        hard = np.asarray(hard, dtype=np.int64)
    n_raw = np.bincount(hard, minlength=K).astype(np.float64)

    q = P64.copy()
    q[np.arange(N), hard] = 0.0
    res = q.sum(axis=1)
    valid = res > 0.0
    zero_res_rows = int((~valid).sum())

    if valid.all():
        q /= res[:, None]
        n_eff = n_raw.copy()
        M = csr_matrix((np.ones(N), (hard, np.arange(N))), shape=(K, N))
        Qsum = np.asarray(M @ q, dtype=np.float64)
    else:
        idx_v = np.flatnonzero(valid)
        hv = hard[idx_v]
        qv = q[idx_v] / res[idx_v, None]
        n_eff = np.bincount(hv, minlength=K).astype(np.float64)
        M = csr_matrix((np.ones(len(idx_v)), (hv, np.arange(len(idx_v)))), shape=(K, len(idx_v)))
        Qsum = np.asarray(M @ qv, dtype=np.float64)

    M_all = csr_matrix((np.ones(N), (hard, np.arange(N))), shape=(K, N))
    Wsum = np.asarray(M_all @ P64, dtype=np.float64)
    pi_sum = P64.sum(axis=0)
    info = dict(
        zero_res_rows=zero_res_rows,
        empty_raw=int((n_raw == 0).sum()),
        empty_eff=int((n_eff == 0).sum()),
        empty_rate_raw=float((n_raw == 0).mean()),
        empty_rate_eff=float((n_eff == 0).mean()),
    )
    return Qsum, n_eff, pi_sum, Wsum, info


def ipf_qi(T: np.ndarray, act: np.ndarray, tol: float = 1e-10, maxit: int = 200):
    """Quasi-independence IPF with structural-zero diagonal on T (A x K).

    Explicitly detects structural non-existence / non-convergence (e.g., FABLE Check B).
    """
    T = np.asarray(T, dtype=np.float64)
    act = np.asarray(act, dtype=np.int64)
    A, K = T.shape
    tot = float(T.sum())
    if A < 2 or tot <= 0.0:
        return np.zeros_like(T), dict(
            iters=0, row_err=0.0, col_err=0.0, converged=False, nonexistent=True
        )
    t = T / tot
    r = t.sum(axis=1)
    c = t.sum(axis=0)
    be = (c > 0).astype(np.float64)
    al = np.ones(A, dtype=np.float64)
    rr = float("inf")
    cc = float("inf")
    empty_support = False

    for it in range(1, maxit + 1):
        d = be.sum() - be[act]
        if np.any(d[r > 0] <= 0):
            empty_support = True
            break
        al = np.where(r > 0, r / np.where(d > 0, d, 1.0), 0.0)
        e = al.sum() - np.bincount(act, weights=al, minlength=K)
        if np.any(e[c > 0] <= 0):
            empty_support = True
            break
        be = np.where(c > 0, c / np.where(e > 0, e, 1.0), 0.0)
        rr = float(np.abs(al * (be.sum() - be[act]) - r).sum())
        cc = float(np.abs(be * (al.sum() - np.bincount(act, weights=al, minlength=K)) - c).sum())
        if rr + cc < tol:
            break

    E = al[:, None] * be[None, :]
    E[np.arange(A), act] = 0.0
    converged = (not empty_support) and (rr + cc < tol)
    nonexistent = empty_support or (not converged and (rr + cc > 1e-4))
    return E * tot, dict(
        iters=int(it),
        row_err=float(rr),
        col_err=float(cc),
        converged=bool(converged),
        nonexistent=bool(nonexistent),
    )


def compute_residual(Qsum: np.ndarray, n: np.ndarray, pi: np.ndarray, null: str = "QI-micro"):
    """Compute positive off-diagonal residual R (K x K) under the requested null."""
    K = len(n)
    act = np.flatnonzero(n > 0)
    Q = np.zeros((K, K), dtype=np.float64)
    Q[act] = Qsum[act] / n[act, None]
    np.fill_diagonal(Q, 0.0)
    info = {}

    if null == "Raw":
        R = Q.copy()
        R[n == 0] = 0.0
        return R, Q, info
    elif null == "Global-Prior":
        E_row = np.broadcast_to(pi, (K, K)).copy()
        R = np.maximum(Q - E_row, 0.0)
    elif null == "Masked-Prior":
        denom = np.maximum(1.0 - pi, 1e-15)
        E_row = pi[None, :] / denom[:, None]
        R = np.maximum(Q - E_row, 0.0)
    elif null == "Log-Lift":
        denom = np.maximum(1.0 - pi, 1e-15)
        E_row = pi[None, :] / denom[:, None]
        ratio = np.where((Q > 0) & (E_row > 0), Q / np.maximum(E_row, 1e-30), 0.0)
        R = np.maximum(np.log(np.maximum(ratio, 1e-30)), 0.0)
        R[Q <= 0] = 0.0
    elif null in ("QI-micro", "QI-macro"):
        T = (Qsum[act] if null == "QI-micro" else Q[act]).copy()
        T[np.arange(len(act)), act] = 0.0
        E, info = ipf_qi(T, act, tol=FROZEN_CONFIG["ipf_tol"], maxit=FROZEN_CONFIG["ipf_maxit"])
        E_row = np.zeros((K, K), dtype=np.float64)
        E_row[act] = E / (n[act, None] if null == "QI-micro" else 1.0)
        R = np.maximum(Q - E_row, 0.0)
    else:
        raise ValueError(f"Unknown null: {null}")

    np.fill_diagonal(R, 0.0)
    R[n == 0] = 0.0
    return R, Q, info


def scale_residual(R: np.ndarray, scaling: str = "row-L2", active_mask: np.ndarray | None = None):
    """Scale rows of residual matrix R; logs zero-residual active rows."""
    out = np.asarray(R, dtype=np.float64).copy()
    nrm2 = np.linalg.norm(out, axis=1)
    rmax = out.max(axis=1)
    if active_mask is not None:
        zero_active = int((active_mask & (nrm2 <= 0)).sum())
    else:
        zero_active = 0

    if scaling == "unscaled":
        pass
    elif scaling == "row-L2":
        ok = nrm2 > 0
        out[ok] /= nrm2[ok, None]
    elif scaling == "row-max":
        ok = rmax > 0
        out[ok] /= rmax[ok, None]
    elif scaling == "sqrt-peak":
        ok = rmax > 0
        out[ok] /= np.sqrt(rmax[ok, None])
    else:
        raise ValueError(f"Unknown scaling: {scaling}")
    return out, dict(zero_res_active=zero_active)


def build_active_tree(
    Rh: np.ndarray,
    n: np.ndarray,
    Q: np.ndarray,
    centroids_bb_plain: np.ndarray | None = None,
    linkage_method: str = "average",
):
    """Build active-source hierarchy and attach empty sources via 3-stage host inheritance.

    linkage_method="average" is the frozen DCH v3 default.
    linkage_method="ward_rh" is ONLY for the Ward control table (Euclidean Ward on row-L2 Rh_A).
    """
    K = len(n)
    act = np.flatnonzero(n > 0)
    emp = np.flatnonzero(n == 0)
    A = len(act)

    if A < 2:
        # Graceful degenerate fallback: single trivial cluster for all cuts
        L = {k: np.zeros(K, dtype=np.int64) for k in range(K, 1, -1)}
        return L, dict(
            A=A,
            empties=len(emp),
            degenerate=True,
            fallback_Q=0,
            fallback_centroid=0,
            host=np.array([], dtype=np.int64),
        )

    Ra = Rh[np.ix_(act, act)]
    if linkage_method == "average":
        S = 0.5 * (Ra + Ra.T)
        np.fill_diagonal(S, 1.0)
        off = ~np.eye(A, dtype=bool)
        hi = float(S[off].max())
        if hi > 1e-12:
            S = S / hi
            np.fill_diagonal(S, 1.0)
        d = np.maximum(1.0 - S, 0.0)
        np.fill_diagonal(d, 0.0)
        Z = linkage(squareform(d, checks=False), method="average")
    elif linkage_method == "ward_rh":
        # Control only: Ward on rows of Rh[act] (already row-L2 normalized, Euclidean)
        Z = linkage(Rh[act], method="ward")
    else:
        raise ValueError(f"Unsupported linkage_method: {linkage_method}")

    # 3-stage host inheritance for empty classes (smallest active index on ties)
    sub = Rh[np.ix_(act, emp)]
    host = np.empty(len(emp), dtype=np.int64)
    fb_q = []
    fb_c = []
    for j, e in enumerate(emp):
        v = sub[:, j]
        if float(v.max()) > 0.0:
            host[j] = int(np.argmax(v))
        else:
            q_col = Q[act, e]
            if float(q_col.max()) > 0.0:
                host[j] = int(np.argmax(q_col))
                fb_q.append(int(e))
            elif centroids_bb_plain is not None:
                # Fallback 2: plain equal-backbone centroid cosine
                sims = centroids_bb_plain[act] @ centroids_bb_plain[e]
                host[j] = int(np.argmax(sims))
                fb_c.append(int(e))
            else:
                host[j] = 0
                fb_c.append(int(e))

    L = {}
    for k in range(A, 1, -1):
        la = fcluster(Z, t=k, criterion="maxclust") - 1
        lab = np.empty(K, dtype=np.int64)
        lab[act] = la
        if len(emp) > 0:
            lab[emp] = la[host]
        L[k] = lab

    return L, dict(
        A=int(A),
        empties=int(len(emp)),
        degenerate=False,
        fallback_Q=len(fb_q),
        fallback_centroid=len(fb_c),
        host=act[host] if len(emp) else np.array([], dtype=np.int64),
    )


def labels_at(L: dict[int, np.ndarray], k: int):
    m = max(L)
    kk = min(k, m)
    return L[kk], kk


def run_dch_from_P(
    P: np.ndarray,
    K: int,
    null: str = "QI-micro",
    scaling: str = "row-L2",
    linkage_method: str = "average",
    centroids_bb_plain: np.ndarray | None = None,
):
    Qsum, n, pi_sum, Wsum, ss_info = suffstats(P, K)
    pi = pi_sum / pi_sum.sum()
    R, Q, ipf_info = compute_residual(Qsum, n, pi, null=null)
    Rh, sc_info = scale_residual(R, scaling=scaling, active_mask=(n > 0))
    L, tr_info = build_active_tree(
        Rh, n, Q, centroids_bb_plain=centroids_bb_plain, linkage_method=linkage_method
    )
    info = dict(ss=ss_info, ipf=ipf_info, scaling=sc_info, tree=tr_info)
    return L, info


def run_dch_v3(
    Xs_q: list[np.ndarray],
    Xs_m: list[np.ndarray],
    ym: np.ndarray,
    K: int,
    kappa: float = FROZEN_CONFIG["kappa"],
    loo: bool = False,
    switch_thresh: float = FROZEN_CONFIG["switch_threshold"],
    device: str = "cuda",
    centroids_bb_plain: np.ndarray | None = None,
    precomputed_deltas: list[float] | None = None,
):
    """Single frozen composite DCH v3 entry point."""
    assert len(Xs_q) == len(Xs_m) and len(Xs_q) >= 1
    if precomputed_deltas is None:
        deltas = [
            compute_delta_s(
                Xq, Xm, loo=loo,
                cal_n=FROZEN_CONFIG["cal_max_queries"],
                seed=FROZEN_CONFIG["cal_seed"],
                device=device,
            )
            for Xq, Xm in zip(Xs_q, Xs_m)
        ]
    else:
        deltas = list(precomputed_deltas)
    gammas = [float(kappa / d) for d in deltas]

    # Step 1: Sum kernel
    Ps_sum = [
        cache_probs_gpu(Xq, Xm, ym, g, K, kernel="sum", loo=loo, device=device)
        for Xq, Xm, g in zip(Xs_q, Xs_m, gammas)
    ]
    P_sum = fuse_probs(Ps_sum)
    hard_sum = P_sum.argmax(axis=1)
    empty_sum_rate = float((np.bincount(hard_sum, minlength=K) == 0).mean())

    # Step 2: Composite switch rule
    if empty_sum_rate > switch_thresh:
        kernel_used = "mean"
        Ps_mean = [
            cache_probs_gpu(Xq, Xm, ym, g, K, kernel="mean", loo=loo, device=device)
            for Xq, Xm, g in zip(Xs_q, Xs_m, gammas)
        ]
        P_used = fuse_probs(Ps_mean)
    else:
        kernel_used = "sum"
        P_used = P_sum

    L, info = run_dch_from_P(
        P_used, K, null="QI-micro", scaling="row-L2", linkage_method="average",
        centroids_bb_plain=centroids_bb_plain,
    )
    info.update(
        kappa=float(kappa),
        deltas=deltas,
        gammas=gammas,
        empty_sum_rate=empty_sum_rate,
        kernel_used=kernel_used,
    )
    return L, P_used, info


def run_softened_probe_v3(
    Z: np.ndarray,
    K: int,
    kappa: float = FROZEN_CONFIG["kappa"],
    centroids_bb_plain: np.ndarray | None = None,
):
    """Unified softened linear-probe rule: tau = Delta_z / kappa (kappa=4.0)."""
    Z64 = np.asarray(Z, dtype=np.float64)
    delta_z = float(np.median(Z64.max(axis=1) - Z64.mean(axis=1)))
    tau = delta_z / float(kappa)
    z = Z64 / tau
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=1, keepdims=True)
    L, info = run_dch_from_P(
        P.astype(np.float32), K, null="QI-micro", scaling="row-L2", linkage_method="average",
        centroids_bb_plain=centroids_bb_plain,
    )
    info.update(kappa=float(kappa), delta_z=delta_z, tau=tau)
    return L, P.astype(np.float32), info
