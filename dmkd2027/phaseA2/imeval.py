import sys, os, numpy as np; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from dch2.frozen import *
from dch2.core import nmi, fcluster, linkage, squareform
from sklearn.metrics import adjusted_rand_score as ari
PT_ = os.environ["DCH_PCFH_TORCH"]; LEG = os.environ["DCH_PCFH"]; sys.path.insert(0, PT_ + "/src"); sys.path.insert(0, PT_ + "/scripts/diagnostics")
from pathlib import Path
import tab_imagenet_nmi as tin
REFS = tin.image_references(Path(LEG)); KREF = tin.IMAGE_REFERENCES; ORDER = list(KREF); K = 1000; W = H + "/work"
def sim_tree(S):
    """Plain full-K tree on a similarity/score matrix (same steps as the repo)."""
    return tree_labels(S)
def z_tree(Z): return {k: fcluster(Z, k, "maxclust") - 1 for k in range(K, 1, -1)}
def snaps_from(L): return {k: [tuple(np.flatnonzero(lab == g)) for g in np.unique(lab)] for k, lab in L.items()}
def evaluate(L, act, val_pred, yv, empty_hosted=True, dp=True):
    """Returns per reference: class-NMI, class-ARI, sample-NMI, coverage, DP on A. L: labels for all K classes at cuts."""
    sn = snaps_from(L); out = {}
    for r, k in KREF.items():
        leaves, truth = REFS[r]
        pred = tin.snapshot_assignments(sn, leaves, k) if r == "artifact_organism" else tin.exact_induced_assignments(sn, leaves, k)
        d = dict(cls=float(nmi(truth, pred)), ari=float(ari(truth, pred)), k=int(len(np.unique(pred))))
        pos = np.full(K, -1); pos[leaves] = np.arange(len(leaves)); tl = np.full(K, -1); tl[leaves] = truth
        m = (tl[yv] >= 0) & (pos[val_pred] >= 0); d["smp"] = float(nmi(tl[yv[m]], pred[pos[val_pred[m]]])); d["smp_cov"] = float(m.mean())
        if dp:
            keep = np.isin(leaves, np.flatnonzero(act)); la = leaves[keep]; ta = truth[keep]; mm = len(la); done = np.eye(mm, dtype=bool); iu = np.triu(np.ones((mm, mm), bool), 1); same = (ta[:, None] == ta[None]) & iu; s = 0.0; prev = None
            for kk in sorted(L, reverse=True):
                lab = np.unique(L[kk][la], return_inverse=True)[1]
                if prev is not None and np.array_equal(lab, prev): continue
                prev = lab; new = (lab[:, None] == lab[None]) & ~done
                if not new.any(): continue
                a, b = np.nonzero(new & same)
                if len(a): g = np.zeros((lab.max() + 1, ta.max() + 1)); np.add.at(g, (lab, ta), 1); s += (g[lab[a], ta[a]] / g.sum(1)[lab[a]]).sum()
                done |= new
            d["dpA"] = float(s / same.sum())
        out[r] = d
    out["mean_cls"] = float(np.mean([out[r]["cls"] for r in KREF])); out["mean_smp"] = float(np.mean([out[r]["smp"] for r in KREF])); out["floor_cls"] = float(min(out[r]["cls"] for r in KREF)); return out
def singles(L, n, k=2):
    lab = L[min(k, max(L))]; sz = np.bincount(lab); s = [int(np.flatnonzero(lab == x)[0]) for x in np.flatnonzero(sz == 1)]; return dict(K=int(len(sz)), biggest=int(sz.max()), singles=len(s), empty_singles=int(sum(n[i] == 0 for i in s)))
def conf_tree(y, pred, method="average"):
    C = np.zeros((K, K)); np.add.at(C, (y, pred), 1.0); r = C.sum(1, keepdims=True); r[r == 0] = 1; Pc = C / r; S = Pc + Pc.T; np.fill_diagonal(S, 0.0); return conf_score_tree(S, method)
def conf_score_tree(S, method="average"):
    sim = 0.5 * (S + S.T); np.fill_diagonal(sim, 1.0); off = ~np.eye(len(S), dtype=bool); hi = sim[off].max()
    if hi > 1e-12: sim = sim / hi; np.fill_diagonal(sim, 1.0)
    d = np.maximum(1 - sim, 0); np.fill_diagonal(d, 0); Z = linkage(squareform(d, checks=False), method=method); return {k: fcluster(Z, k, "maxclust") - 1 for k in range(len(S), 1, -1)}
