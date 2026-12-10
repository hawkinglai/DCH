"""Exact evaluation + joint class-level bootstrap with BCa/basic/percentile CIs and Holm."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from sklearn.metrics import normalized_mutual_info_score as nmi
from .core import labels_at


def _exact_induced_pred(L: dict[int, np.ndarray], leaves: np.ndarray, k_target: int) -> np.ndarray:
    """Exact induced cut for a subset of leaves (matches ImageNet-1K subset references).

    Finds the cut k in L whose restriction to `leaves` has exactly k_target groups
    (or closest if ties skip k_target, matching tab_imagenet_nmi.exact_induced_assignments).
    """
    best_lab = None
    best_diff = 10**9
    for k in sorted(L.keys(), reverse=True):
        sub = L[k][leaves]
        ng = len(np.unique(sub))
        diff = abs(ng - k_target)
        if diff < best_diff:
            best_diff = diff
            best_lab = sub
            if diff == 0:
                break
    return best_lab


def get_ref_predictions(L: dict[int, np.ndarray], refs: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract (leaves, truth, pred) per reference.

    Each ref entry in `refs` is a dict:
      dict(leaves=np.ndarray[int], truth=np.ndarray[int], k=int, induced=bool)
    """
    out = {}
    for rname, spec in refs.items():
        leaves = np.asarray(spec["leaves"], dtype=np.int64)
        truth = np.asarray(spec["truth"], dtype=np.int64)
        k = int(spec["k"])
        if spec.get("induced", False):
            pred = _exact_induced_pred(L, leaves, k)
        else:
            lab, _ = labels_at(L, k)
            pred = lab[leaves]
        out[rname] = (leaves, truth, pred)
    return out


def eval_refs(L: dict[int, np.ndarray], refs: dict, primary_keys: list[str] | None = None) -> dict:
    """Compute per-reference Class-NMI and primary mean."""
    preds = get_ref_predictions(L, refs)
    per_ref = {r: float(nmi(tr, pr)) for r, (_, tr, pr) in preds.items()}
    pkeys = primary_keys if primary_keys is not None else list(refs.keys())
    primary = float(np.mean([per_ref[r] for r in pkeys]))
    return dict(per_ref=per_ref, primary=primary, primary_keys=list(pkeys))


def _stat_from_preds(preds_dict: dict, pkeys: list[str], sample_idx: np.ndarray, K: int) -> float:
    """Evaluate primary mean Class-NMI on a bootstrap/jackknife sample of leaf indices (0..K-1)."""
    # Map global leaf index -> counts or positions in sample_idx
    vals = []
    for r in pkeys:
        leaves, truth, pred = preds_dict[r]
        if len(leaves) == K and np.array_equal(leaves, np.arange(K)):
            vals.append(float(nmi(truth[sample_idx], pred[sample_idx])))
        else:
            pos = np.full(K, -1, dtype=np.int64)
            pos[leaves] = np.arange(len(leaves))
            loc = pos[sample_idx]
            loc = loc[loc >= 0]
            if len(loc) < 2:
                vals.append(0.0)
            else:
                vals.append(float(nmi(truth[loc], pred[loc])))
    return float(np.mean(vals))


def joint_class_bootstrap(
    L_main: dict[int, np.ndarray],
    L_base: dict[int, np.ndarray],
    refs: dict,
    K: int,
    primary_keys: list[str] | None = None,
    B: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired JOINT class-level bootstrap over all K leaf classes simultaneously.

    Resamples 0..K-1 with replacement ONCE per draw and applies it to ALL references
    jointly (fixing FABLE A8). Computes point diff, bootstrap bias, percentile 95% CI,
    basic 95% CI, BCa 95% CI (exact leave-one-class-out jackknife), and two-sided p.
    """
    pkeys = primary_keys if primary_keys is not None else list(refs.keys())
    pm = get_ref_predictions(L_main, refs)
    pb = get_ref_predictions(L_base, refs)

    full = np.arange(K, dtype=np.int64)
    s_main = _stat_from_preds(pm, pkeys, full, K)
    s_base = _stat_from_preds(pb, pkeys, full, K)
    theta_hat = s_main - s_base

    rng = np.random.default_rng(seed)
    diffs = np.empty(B, dtype=np.float64)
    for b in range(B):
        draw = rng.integers(0, K, size=K)
        diffs[b] = _stat_from_preds(pm, pkeys, draw, K) - _stat_from_preds(pb, pkeys, draw, K)

    boot_mean = float(diffs.mean())
    bias = boot_mean - theta_hat
    lo_q = float(np.quantile(diffs, alpha / 2.0))
    hi_q = float(np.quantile(diffs, 1.0 - alpha / 2.0))
    ci_pct = [lo_q, hi_q]
    ci_basic = [2.0 * theta_hat - hi_q, 2.0 * theta_hat - lo_q]

    # Exact leave-one-class-out jackknife for BCa acceleration
    jack = np.empty(K, dtype=np.float64)
    for j in range(K):
        idx_j = np.delete(full, j)
        jack[j] = _stat_from_preds(pm, pkeys, idx_j, K) - _stat_from_preds(pb, pkeys, idx_j, K)
    j_mean = jack.mean()
    u = j_mean - jack
    denom = 6.0 * (np.sum(u ** 2) ** 1.5)
    acc = float(np.sum(u ** 3) / denom) if denom > 1e-15 else 0.0

    # Bias-correction z0 (clamped away from 0/1 to avoid inf)
    prop_lt = float(np.mean(diffs < theta_hat))
    prop_eq = float(np.mean(diffs == theta_hat))
    if prop_eq == 1.0:
        ci_bca = [theta_hat, theta_hat]
        p_two = 1.0
    else:
        p0 = np.clip(prop_lt + 0.5 * prop_eq, 1.0 / (2.0 * B), 1.0 - 1.0 / (2.0 * B))
        z0 = float(norm.ppf(p0))
        z_lo = float(norm.ppf(alpha / 2.0))
        z_hi = float(norm.ppf(1.0 - alpha / 2.0))

        def _bca_q(z_a):
            num = z0 + z_a
            den = 1.0 - acc * num
            if abs(den) < 1e-12:
                return alpha / 2.0 if z_a < 0 else 1.0 - alpha / 2.0
            return float(np.clip(norm.cdf(z0 + num / den), 0.0, 1.0))

        ci_bca = [float(np.quantile(diffs, _bca_q(z_lo))), float(np.quantile(diffs, _bca_q(z_hi)))]
        # Two-sided paired bootstrap p-value (exact add-one smoothing)
        p_pos = (1.0 + float(np.sum(diffs <= 0.0))) / (B + 1.0)
        p_neg = (1.0 + float(np.sum(diffs >= 0.0))) / (B + 1.0)
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))

    return dict(
        main=float(s_main),
        base=float(s_base),
        diff=float(theta_hat),
        boot_mean=boot_mean,
        bias=float(bias),
        ci_pct=ci_pct,
        ci_basic=ci_basic,
        ci_bca=ci_bca,
        acc=float(acc),
        p_raw=p_two,
        B=int(B),
        seed=int(seed),
    )


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running = max(running, val)
        adj[k] = float(running)
    return {k: adj[k] for k in pvals}
