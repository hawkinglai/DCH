"""DCH 2.0 -- FROZEN (handoff 03). max-shift kernel + QI-micro + row-L2 + scheme C (active tree + max-incoming host inheritance).
Any change to this file or to core.py / active_tree.py invalidates DCH2_FROZEN.sha256."""
import numpy as np
from .core import stable_probs, fuse, suffstats, ipf, residual, normalise, tree_labels
from .active_tree import active_tree_labels
CONFIG = dict(null="QI-micro", norm="row-L2", tree="scheme-C active tree + max-incoming inheritance", linkage="average", ipf_tol=1e-10, ipf_maxit=200, argmax_ties="smallest class index", fusion="0.5*(a+b)/row-sum")

def q_from(Qsum, n):
    Q = np.zeros_like(Qsum); act = n > 0; Q[act] = Qsum[act] / n[act, None]; np.fill_diagonal(Q, 0.0); return Q

def dch2_labels(Qsum, n, pi, null="QI-micro", norm="row-L2"):
    """Returns (L, info): L[k] = length-K labels for k in A..2, empties inherit host; info has A, host, fallbacks, IPF."""
    R, ipf_info = residual(Qsum, n, pi, null); Rh = normalise(R, norm); L, info = active_tree_labels(Rh, n, Q=q_from(Qsum, n)); info["ipf"] = ipf_info; return L, info

def labels_at(L, K):
    m = max(L); return L[min(K, m)], min(K, m)

def dp_on_A(L, act, parent):
    """Class-level dendrogram purity over active classes only (scheme C)."""
    parent = np.asarray(parent)[act]; m = len(parent); done = np.eye(m, dtype=bool); iu = np.triu(np.ones((m, m), bool), 1); same = (parent[:, None] == parent[None]) & iu; tot = int(same.sum()); s = 0.0; prev = None
    for k in sorted(L, reverse=True):
        lab = np.unique(L[k][act], return_inverse=True)[1]
        if prev is not None and np.array_equal(lab, prev): continue
        prev = lab; new = (lab[:, None] == lab[None]) & ~done
        if not new.any(): continue
        a, b = np.nonzero(new & same)
        if len(a): g = np.zeros((lab.max() + 1, parent.max() + 1)); np.add.at(g, (lab, parent), 1); s += (g[lab[a], parent[a]] / g.sum(1)[lab[a]]).sum()
        done |= new
    return s / tot if tot else float("nan")
