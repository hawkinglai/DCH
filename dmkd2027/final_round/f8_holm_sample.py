"""F8 (FINAL_ROUND_SPEC_2026-12-11): one inference family for Table 1A and Sample-NMI intervals. CPU only.
(1) 5-reference Class-NMI: DCH vs all 16 comparison trees (10 centroids, Mean-Prob, Confusion-Sim/Cache/Centroid,
    L2H-TURTLE, Linear Probe + L2H), paired joint class bootstrap (dch_v3.joint_class_bootstrap, B=1000, seed 0, BCa),
    one Holm family over the 16.
(2) 5-reference Sample-NMI with the fixed kappa=4 cache top-1 predictor on the 50k validation images (the Table 1A
    Sample-NMI column, V4 R5.2 smp5_fixed_cache): paired class-cluster bootstrap (resample the 1000 classes with
    replacement, each class with all its validation items; same draws for both trees), B=1000, seed 0, BCa with exact
    leave-one-class-out jackknife, add-one two-sided p; Holm over the same 16.
Trees are rebuilt exactly as v4_controls/r_imnet.py (same files, same functions). Usage: python f8_holm_sample.py NPROC
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls")
import numpy as np
from common import *
from trees import *
from multiprocessing import Pool
from scipy.stats import norm
OUT = f"{W}/final_round/F8"; os.makedirs(OUT, exist_ok=True)
K = 1000; BBS = ("dinov2", "clipvitL14")
import imeval as I
from dch2.core import nmi


def load_shards(d, nsh=8):
    out = {}
    for s in range(nsh):
        z = np.load(f"{WORK}/{d}/shard_{s}of{nsh}.npz")
        for k in z.files:
            if k in ("a", "b"):
                continue
            v = z[k]
            if k.startswith(("Q_", "n_", "pi_", "W_", "zero_res_")):
                out[k] = out.get(k, 0) + v
            else:
                out.setdefault(k, []).append(v)
    for k, v in list(out.items()):
        if isinstance(v, list):
            out[k] = np.concatenate(v)
    return out


def build_trees():
    yt, yv = imnet_labels()
    clean = load_shards("imnet_loo_clean"); ext = load_shards("imnet_loo_extras")
    top1 = ext["top1_sum"].astype(np.int64)
    oof = {}
    for s in range(8):
        z = np.load(f"{WORK}/imnet_oof/shard_{s}of8.npz")
        for k in ("idx", "pred"):
            oof.setdefault(k, []).append(z[k])
    oof_pred = np.full(len(yt), -1, np.int64); oof_pred[np.concatenate(oof["idx"])] = np.concatenate(oof["pred"]).astype(np.int64); assert (oof_pred >= 0).all()
    Xs = [np.load(f"{D}/representations/{bb}/imagenet_train.npy", mmap_mode="r") for bb in BBS]
    from dch_v3 import all_centroid_trees
    ctrees, creps = all_centroid_trees(Xs, yt, K)
    dch = dch_from_stats(clean["Q_sum_argmax"], clean["n_sum_argmax"], clean["pi_sum_argmax"], bb_plain=creps["bb_plain"])
    cnt = np.bincount(yt, minlength=K).astype(np.float64); Mbar = ext["W_y"] / cnt[:, None]; np.fill_diagonal(Mbar, 0.0)
    T = {f"centroid_{m}": ctrees[m] for m in ctrees}
    T["Mean-Prob"] = labels_from_Z(sim_upgma_Z(Mbar), K)
    T["Confusion-Sim"] = labels_from_Z(conf_Z(conf_matrix(yt, top1, K)), K)
    T["Confusion-Cache"] = labels_from_Z(conf_Z(conf_matrix(yt, oof_pred, K)), K)
    T["Confusion-Centroid"] = labels_from_Z(conf_Z(conf_matrix(yt, np.load(f"{PD}/work/seen/imnet_cen_oof.npy").astype(np.int64), K)), K)
    T["L2H-TURTLE"] = I.z_tree(np.load(os.environ["DCH_WORK"] + "/artifacts/l2h_turtle.npy"))
    zl = np.load(f"{WORK}/l2h_probe_oof_full_tau1_labels.npz"); T["Linear Probe + L2H"] = {int(k): zl[k] for k in zl.files}
    leaf = np.load(f"{WORK}/imnet_val_P_k4.npy").argmax(1)
    return dch["L"], T, leaf, yv


def sample_parts(L, leaf, yv):
    """Per 5-reference item arrays (true coarse, predicted coarse, item class), same masking as imeval.evaluate."""
    _, k6, k5 = imnet_refs(); sn = I.snaps_from(L); parts = {}
    for r in k5:
        leaves, truth = I.REFS[r]; k = I.KREF[r]
        pred = I.tin.exact_induced_assignments(sn, leaves, k)
        pos = np.full(K, -1); pos[leaves] = np.arange(len(leaves)); tl = np.full(K, -1); tl[leaves] = truth
        m = (tl[yv] >= 0) & (pos[leaf] >= 0)
        parts[r] = (tl[yv[m]], pred[pos[leaf[m]]], yv[m])
    return parts


def smp_stat(parts, cls_counts):
    """Mean over references of NMI with items weighted by how often their class was drawn."""
    vals = []
    for r, (t, p, c) in parts.items():
        w = cls_counts[c]; keep = w > 0
        vals.append(nmi(np.repeat(t[keep], w[keep]), np.repeat(p[keep], w[keep])))
    return float(np.mean(vals))


def smp_boot(args):
    name, pm, pb, B = args
    full = np.ones(K, np.int64); th = smp_stat(pm, full) - smp_stat(pb, full); sm = smp_stat(pm, full); sb = smp_stat(pb, full)
    rng = np.random.default_rng(0); diffs = np.empty(B)
    for b in range(B):
        cc = np.bincount(rng.integers(0, K, size=K), minlength=K); diffs[b] = smp_stat(pm, cc) - smp_stat(pb, cc)
    jack = np.empty(K)
    for j in range(K):
        cc = full.copy(); cc[j] = 0; jack[j] = smp_stat(pm, cc) - smp_stat(pb, cc)
    u = jack.mean() - jack; den = 6.0 * (np.sum(u ** 2) ** 1.5); acc = float(np.sum(u ** 3) / den) if den > 1e-15 else 0.0
    p0 = np.clip(np.mean(diffs < th) + 0.5 * np.mean(diffs == th), 1 / (2 * B), 1 - 1 / (2 * B)); z0 = norm.ppf(p0)
    def q(za):
        n_ = z0 + za; d_ = 1 - acc * n_
        return float(np.clip(norm.cdf(z0 + n_ / d_), 0, 1))
    ci = [float(np.quantile(diffs, q(norm.ppf(0.025)))), float(np.quantile(diffs, q(norm.ppf(0.975))))]
    p = float(min(1.0, 2 * min((1 + np.sum(diffs <= 0)) / (B + 1), (1 + np.sum(diffs >= 0)) / (B + 1))))
    return name, dict(main=sm, base=sb, diff=th, ci_bca=ci, ci_pct=[float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))], acc=acc, p_raw=p, B=B, seed=0)


def cls_boot(args):
    name, Lm, Lb = args
    return name, boot_vs(Lm, Lb, 5)


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    t0 = time.time(); fc = frozen_check(); assert fc["ok"], fc
    L_dch, T, leaf, yv = build_trees(); print("trees", len(T), f"{time.time() - t0:.0f}s", flush=True)
    from dch_v3.eval_stats import holm_bonferroni
    with Pool(nproc) as pool:
        cls = dict(pool.map(cls_boot, [(n, L_dch, L) for n, L in T.items()]))
    print("class bootstrap done", f"{time.time() - t0:.0f}s", flush=True)
    pd = sample_parts(L_dch, leaf, yv)
    with Pool(nproc) as pool:
        smp = dict(pool.map(smp_boot, [(n, pd, sample_parts(L, leaf, yv), 1000) for n, L in T.items()]))
    hc = holm_bonferroni({n: v["p_raw"] for n, v in cls.items()}); hs = holm_bonferroni({n: v["p_raw"] for n, v in smp.items()})
    for n in T:
        cls[n]["p_holm16"] = hc[n]; smp[n]["p_holm16"] = hs[n]
    gate = dict(dch_cls5=cls[next(iter(cls))]["main"], dch_smp5=smp[next(iter(smp))]["main"], expected_table1a=dict(cls5=0.817, smp5=0.806))
    out = dict(spec="F8: unified Holm (16 comparisons) on 5-ref Class-NMI and 5-ref Sample-NMI (fixed cache predictor), ImageNet-1K",
               class_nmi=cls, sample_nmi=smp, gate=gate, frozen_check_end=frozen_check(), hardware=hardware(), seconds=time.time() - t0)
    json.dump(out, open(f"{OUT}/F8_raw.json", "w"), indent=1, default=float); print("DONE", f"{time.time() - t0:.0f}s", flush=True)
