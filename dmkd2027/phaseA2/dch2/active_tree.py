"""Active-tree + max-incoming attachment (02d). Self-contained; uses dch2.core null/normalise."""
import numpy as np, sys, os
sys.dont_write_bytecode = True
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

def active_tree_labels(Rh, n, Q=None, host_scores=None):
    """Rh: K x K normalised residual (inactive rows zero). Returns (L, info). L[k] = length-K labels for k in A..2."""
    K = len(n); act = np.flatnonzero(n > 0); emp = np.flatnonzero(n == 0); A = len(act); Ra = Rh[np.ix_(act, act)]
    S = 0.5 * (Ra + Ra.T); np.fill_diagonal(S, 1.0); off = ~np.eye(A, dtype=bool); hi = S[off].max()
    if hi > 1e-12: S = S / hi; np.fill_diagonal(S, 1.0)
    d = np.maximum(1.0 - S, 0.0); np.fill_diagonal(d, 0.0); Z = linkage(squareform(d, checks=False), method="average")
    # hosts
    sub = Rh[np.ix_(act, emp)]                       # rows a active, cols e empty
    host = np.empty(len(emp), dtype=np.int64); fb_q = []; fb_c = []
    for j, e in enumerate(emp):
        v = sub[:, j]; m = v.max()
        if m > 0: host[j] = int(np.argmax(v))           # ties: smallest active index (np.argmax)
        else:
            if Q is None: raise ValueError("Q needed for fallback")
            q = Q[act, e]
            if q.max() > 0: host[j] = int(np.argmax(q)); fb_q.append(int(e))
            else: fb_c.append(int(e)); raise RuntimeError(f"centroid fallback required for class {e}: not implemented by pre-registration")
    L = {}
    for k in range(A, 1, -1):
        la = fcluster(Z, t=k, criterion="maxclust") - 1; lab = np.empty(K, dtype=np.int64); lab[act] = la; lab[emp] = la[host]; L[k] = lab
    return L, dict(A=A, empties=len(emp), fallback_Q=len(fb_q), fallback_centroid=len(fb_c), host=act[host] if len(emp) else np.array([], int))

def dp_levels(L, parents):
    """Class-level DP over all K classes using snapshots k in A..2; empties inherit host label, so host-empty pairs meet at k=A."""
    ps = [np.asarray(p) for p in parents]; n = len(ps[0]); done = np.eye(n, dtype=bool); iu = np.triu(np.ones((n, n), bool), 1); s = [0.0] * len(ps)
    same = [(p[:, None] == p[None]) & iu for p in ps]; prev = None
    for k in sorted(L, reverse=True):
        lab = L[k]
        if prev is not None and np.array_equal(lab, prev): continue
        prev = lab; new = (lab[:, None] == lab[None]) & ~done
        if not new.any(): continue
        for j, p in enumerate(ps):
            a, b = np.nonzero(new & same[j])
            if len(a): g = np.zeros((lab.max() + 1, p.max() + 1)); np.add.at(g, (lab, p), 1); s[j] += (g[lab[a], p[a]] / g.sum(1)[lab[a]]).sum()
        done |= new
    return [s[j] / same[j].sum() for j in range(len(ps))]
