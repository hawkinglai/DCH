"""DCH 2.0 smoke core. Self-contained; reads nothing from and writes nothing to the original repos."""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import normalized_mutual_info_score as nmi

# ---------- max-shift stable cache kernel ----------
def stable_probs(fq, fm, ym, gamma, k, loo=False, block=512):
    """P_ic = sum_{m in c} exp(-g(1-s)) / sum. Row shift by max s (after LOO removal); no clamp; zero rows raise."""
    fq = fq.astype(np.float64) if fq.dtype == np.float16 else fq.astype(np.float32)
    fq = fq / np.linalg.norm(fq, axis=1, keepdims=True); fm = fm.astype(np.float32); fm = fm / np.linalg.norm(fm, axis=1, keepdims=True)
    fq = fq.astype(np.float32)
    o = np.argsort(ym, kind="stable"); fm = fm[o]; b = np.flatnonzero(np.r_[True, np.diff(ym[o]) > 0]); cls = ym[o][b]
    inv = np.empty(len(o), dtype=np.int64); inv[o] = np.arange(len(o))
    P = np.zeros((len(fq), k), dtype=np.float32)
    for s in range(0, len(fq), block):
        S = fq[s:s + block] @ fm.T
        if loo: S[np.arange(len(S)), inv[s:s + len(S)]] = -np.inf
        mx = S.max(1, keepdims=True)
        if not np.all(np.isfinite(mx)): raise FloatingPointError(f"row without any memory neighbour in block {s}")
        Z = np.add.reduceat(np.exp(gamma * (S - mx)).astype(np.float64), b, axis=1)
        tot = Z.sum(1, keepdims=True)
        if not np.all(tot > 0): raise FloatingPointError("zero row")
        P[s:s + len(S)][:, cls] = (Z / tot).astype(np.float32)
    return P

def fuse(a, b):
    p = 0.5 * (a + b); return p / p.sum(1, keepdims=True)

# ---------- reassignment sufficient statistics (robust: no 1e-12 clamp) ----------
def suffstats(p, k, hard=None, weights=None):
    """Returns Qsum (sum over queries of masked-renormalised rows per source), n, pi_sum, Wsum (unmasked row sums per source)."""
    p = np.asarray(p, dtype=np.float64)
    if hard is None: hard = p.argmax(1)
    n = np.bincount(hard, minlength=k).astype(np.float64)
    q = p.copy(); q[np.arange(len(p)), hard] = 0.0
    res = q.sum(1)
    if np.any(res <= 0): raise FloatingPointError(f"{np.sum(res <= 0)} rows with zero residual")
    q /= res[:, None]
    # exact sparse-free accumulation
    from scipy.sparse import csr_matrix
    M = csr_matrix((np.ones(len(p)), (hard, np.arange(len(p)))), shape=(k, len(p)))
    return np.asarray(M @ q), n, p.sum(0), np.asarray(M @ p)

# ---------- nulls ----------
def ipf(T, tol=1e-10, maxit=200):
    """Quasi-independence IPF with structural-zero diagonal; T is (A x K) with active-row index `rows`."""
    T, rows = T; A, K = T.shape; tot = T.sum()
    t = T / tot; r, c = t.sum(1), t.sum(0); be = (c > 0).astype(float); al = np.ones(A)
    self_b = rows
    for it in range(1, maxit + 1):
        d = be.sum() - be[self_b]
        if np.any(d <= 0): raise FloatingPointError("empty row support")
        al = r / d
        e = al.sum() - np.bincount(self_b, weights=al, minlength=K)
        be = np.where(c > 0, c / np.where(e > 0, e, 1.0), 0.0)
        # errors of the current fit
        rr = np.abs(al * (be.sum() - be[self_b]) - r).sum(); cc = np.abs(be * (al.sum() - np.bincount(self_b, weights=al, minlength=K)) - c).sum()
        if rr + cc < tol: break
    E = al[:, None] * be[None, :]; E[np.arange(A), self_b] = 0.0
    return E * tot, dict(iters=it, row_err=float(rr), col_err=float(cc), converged=bool(rr + cc < tol))

def residual(Qsum, n, pi, kind):
    K = len(n); act = np.flatnonzero(n > 0); Q = np.zeros((K, K)); Q[act] = Qsum[act] / n[act, None]
    np.fill_diagonal(Q, 0.0); info = {}
    if kind == "eq8": null = np.broadcast_to(pi, (K, K)).copy()
    elif kind == "masked": null = pi[None, :] / (1.0 - pi)[:, None]
    elif kind in ("QI-micro", "QI-macro"):
        T = (Qsum[act] if kind == "QI-micro" else Q[act]).copy(); T[np.arange(len(act)), act] = 0.0
        E, info = ipf((T, act)); null = np.zeros((K, K)); null[act] = E / (n[act, None] if kind == "QI-micro" else 1.0)
    else: raise ValueError(kind)
    R = np.maximum(Q - null, 0.0); np.fill_diagonal(R, 0.0); R[n == 0] = 0.0
    return R, info

def macro_prior(W, n):
    act = n > 0; m = (W[act] / n[act, None]).mean(0); return m / m.sum()

# ---------- normalisations ----------
def normalise(R, kind):
    if kind == "debias-only": return R.copy()
    m = R.max(1, keepdims=True); out = R.copy(); ok = m[:, 0] > 0
    if kind == "row-max": out[ok] /= m[ok]
    elif kind == "sqrt-peak": out[ok] /= np.sqrt(m[ok])
    elif kind == "row-L2": out[ok] /= np.linalg.norm(R[ok], axis=1, keepdims=True)
    else: raise ValueError(kind)
    return out

# ---------- tree (same steps as repo fit_symmetric_score_hierarchy) ----------
def tree_labels(S):
    k = len(S); sim = 0.5 * (S + S.T); np.fill_diagonal(sim, 1.0); off = ~np.eye(k, dtype=bool); hi = sim[off].max()
    if hi > 1e-12: sim = sim / hi; np.fill_diagonal(sim, 1.0)
    d = np.maximum(1.0 - sim, 0.0); np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    return {kk: fcluster(Z, t=kk, criterion="maxclust") - 1 for kk in range(k, 1, -1)}

def dp_fast(L, parent):
    """Equals repo dendrogram_purity (full cuts k..2): first level where a pair co-occurs; purity of that group for the pair's parent."""
    parent = np.asarray(parent); n = len(parent); done = np.eye(n, dtype=bool); tot = 0; s = 0.0
    same = parent[:, None] == parent[None]; iu = np.triu(np.ones((n, n), bool), 1); tot = int((same & iu).sum())
    for k in sorted(L, reverse=True):
        lab = L[k]; new = (lab[:, None] == lab[None]) & ~done
        if not new.any(): continue
        a, b = np.nonzero(new & same & iu)
        if len(a):
            g = np.zeros((lab.max() + 1, parent.max() + 1)); np.add.at(g, (lab, parent), 1); sz = g.sum(1)
            s += (g[lab[a], parent[a]] / sz[lab[a]]).sum()
        done |= new
    return s / tot

def evaluate(L, parents, levels, leaf, y_val, with_dp=True):
    out = {}
    for lv, K in levels.items():
        lab = L[K]; p = parents[lv]
        out[lv] = dict(class_nmi=nmi(p, lab), sample_nmi=nmi(p[y_val], lab[leaf]), dp=dp_fast(L, p) if with_dp else np.nan)
    return out
