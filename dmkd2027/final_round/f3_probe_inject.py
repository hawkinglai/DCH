"""F3 (FINAL_ROUND_SPEC_2026-12-11): same frozen features, different classifier. A linear probe is trained on the full
training set with injected class-pair behaviour; every output-based method reads the same probe's validation outputs.
Conditions x seeds {0,1,2}: Clean; Soft rho in {.1,.2,.3} (A target (1-rho)e_A + rho e_B, B symmetric); Hard rho in
{.1,.2,.4} (rho of A's training labels set to B, rng 3000+seed, B symmetric); Hub eps in {.05,.1} on top of Soft .2
(every target mixed (1-eps) t + eps e_H); Hub-only eps .1. Probe: linear, AdamW lr 1e-3, 30 epochs, batch 4096
(ImageNet) / 256 (CIFAR), weight decay 0 (chosen in every fold of e4_<ds>_probe.json), fused L2-normalised
DINOv2+CLIP features as phaseD/e4_probe.py. DCH = run_softened_probe_v3 (tau = Delta_z/4). Pairs: 10 disjoint pairs,
rng 2027, different top groups, LCA >= K/4 in the Clean seed-0 DCH tree and the equal-backbone mean-centered UPGMA tree;
hub class H by rng 2028. Usage: python f3_probe_inject.py {imagenet|cifar} GPU
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls")
import numpy as np, torch, torch.nn.functional as F
from common import *
from trees import *
set_precision()
import small_main as SM
from dch_v3.core import run_softened_probe_v3, run_dch_from_P, suffstats, compute_residual, scale_residual, labels_at
from dch_v3 import all_centroid_trees, eval_refs
from scipy.stats import wilcoxon
ds, gpu = sys.argv[1], int(sys.argv[2]); dev = f"cuda:{gpu}"
OUT = f"{W}/final_round/F3"; os.makedirs(OUT, exist_ok=True)
NAME, K, BS = {"cifar": ("cifar100", 100, 256), "imagenet": ("imagenet", 1000, 4096)}[ds]
EPOCHS, LR, WD = 30, 1e-3, 0.0
BBS = ("dinov2", "clipvitL14")


def labels():
    if ds == "imagenet":
        return imnet_labels()
    return np.load(f"{D}/labels/cifar100_train.npy").astype(np.int64), np.load(f"{D}/labels/cifar100_val.npy").astype(np.int64)


def refs_and_keys():
    if ds == "imagenet":
        refs, k6, k5 = imnet_refs(); return refs, k5, 13
    import pickle
    tr = pickle.load(open(f"{D}/datasets/cifar-100-python/train", "rb"), encoding="latin1")
    fine, coarse = np.array(tr["fine_labels"]), np.array(tr["coarse_labels"]); par = np.zeros(K, np.int64); par[fine] = coarse
    return {"coarse20": dict(leaves=np.arange(K), truth=par, k=20, induced=False)}, ["coarse20"], 20


def load_gpu(split):
    parts = []
    for r in BBS:
        X = np.load(f"{D}/representations/{r}/{NAME}_{split}.npy", mmap_mode="r"); T = torch.empty(X.shape, dtype=torch.float32, device=dev)
        for s in range(0, len(X), 65536):
            T[s:s + 65536] = F.normalize(torch.from_numpy(np.array(X[s:s + 65536], np.float32)).to(dev), dim=1)
        parts.append(T)
    return torch.cat(parts, 1)


def train_probe(X, tidx, tw, seed):
    torch.manual_seed(seed); g = torch.Generator(device="cpu").manual_seed(seed)
    m = torch.nn.Linear(X.shape[1], K).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD); N = X.shape[0]
    for ep in range(EPOCHS):
        perm = torch.randperm(N, generator=g).to(dev)
        for s in range(0, N, BS):
            b = perm[s:s + BS]; lsm = F.log_softmax(m(X[b]), 1); loss = -(tw[b] * lsm.gather(1, tidx[b])).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m


@torch.no_grad()
def logits(m, V):
    return torch.cat([m(V[s:s + 65536]).float() for s in range(0, len(V), 65536)]).cpu().numpy().astype(np.float64)


def targets(y, cond, pairs, H, seed):
    """(N,3) class indices and weights."""
    N = len(y); idx = np.stack([y, y, y], 1); w = np.zeros((N, 3)); w[:, 0] = 1.0; kind = cond["kind"]
    ylab = y.copy()
    if kind == "hard":
        rng = np.random.default_rng(3000 + seed)
        for a, b in pairs:
            for s, t in ((a, b), (b, a)):
                ii = np.flatnonzero(y == s); pick = rng.choice(ii, size=int(round(cond["rho"] * len(ii))), replace=False); ylab[pick] = t
        idx = np.stack([ylab, ylab, ylab], 1)
    if kind in ("soft", "hub"):
        rho = cond["rho"]
        for a, b in pairs:
            for s, t in ((a, b), (b, a)):
                ii = y == s; idx[ii, 1] = t; w[ii, 0] = 1 - rho; w[ii, 1] = rho
    if kind in ("hub", "hubonly"):
        eps = cond["eps"]; w[:, :2] *= (1 - eps); idx[:, 2] = H; w[:, 2] = eps
    return idx, w, ylab


CONDS = [dict(name="clean", kind="clean")] + [dict(name=f"soft{r}", kind="soft", rho=r) for r in (0.1, 0.2, 0.3)] + \
        [dict(name=f"hard{r}", kind="hard", rho=r) for r in (0.1, 0.2, 0.4)] + [dict(name=f"hub{e}", kind="hub", rho=0.2, eps=e) for e in (0.05, 0.1)] + \
        [dict(name="hubonly0.1", kind="hubonly", eps=0.1)]


def labs_stack(L):
    ks = sorted(L, reverse=True); return ks, np.stack([np.asarray(L[k]) for k in ks])


def lca(ks, S, a, b):
    same = S[:, a] == S[:, b]
    if not same.any():
        return 1, K
    i = int(np.argmax(same)); return ks[i], int((S[i] == S[i, a]).sum())


def hitpairs(ks, S, mx=5):
    out = set()
    for row in S:
        cnt = np.bincount(row)
        for g in np.flatnonzero((cnt >= 2) & (cnt <= mx)):
            mem = np.flatnonzero(row == g)
            for i in range(len(mem)):
                for j in range(i + 1, len(mem)):
                    out.add(int(mem[i]) * K + int(mem[j]))
    return out


def pct(M, a, b):
    iu = np.triu_indices(K, 1); v = M[iu]; x = M[a, b]; return float((np.sum(v < x) + 0.5 * np.sum(v == x)) / len(v))


def dch_matrix(P, null, scaling):
    Qs, n, pis, _, _ = suffstats(P, K); R, Q, _ = compute_residual(Qs, n, pis / pis.sum(), null=null); Rh, _ = scale_residual(R, scaling, n > 0)
    return 0.5 * (Rh + Rh.T)


def methods_from_outputs(Z, yv, cent):
    L_dch, P, info = run_softened_probe_v3(Z, K); P64 = P.astype(np.float64); tau = info["tau"]; T = {}
    T["DCH"] = (L_dch, dch_matrix(P, "QI-micro", "row-L2"))
    T["Raw"] = (run_dch_from_P(P, K, null="Raw", scaling="unscaled")[0], dch_matrix(P, "Raw", "unscaled"))
    T["Global-Prior"] = (run_dch_from_P(P, K, null="Global-Prior", scaling="row-L2")[0], dch_matrix(P, "Global-Prior", "row-L2"))
    cnt = np.bincount(yv, minlength=K).astype(np.float64); Mb = np.zeros((K, K)); np.add.at(Mb, yv, P64); Mb /= np.maximum(cnt, 1)[:, None]; np.fill_diagonal(Mb, 0)
    T["Mean-Prob"] = (labels_from_Z(sim_upgma_Z(Mb), K), 0.5 * (Mb + Mb.T))
    C = conf_matrix(yv, Z.argmax(1), K); r = C.sum(1, keepdims=True); r[r == 0] = 1; Pc = C / r; Sc = Pc + Pc.T; np.fill_diagonal(Sc, 0)
    T["Confusion-Sim"] = (labels_from_Z(conf_Z(C), K), Sc)
    T["L2H (softened)"] = (SM.steps_labels(SM.l2h_steps(Z / tau), K), None)
    T["L2H (tau=1)"] = (SM.steps_labels(SM.l2h_steps(Z.copy()), K), None)
    T.update(cent)
    return T, dict(tau=float(tau), active=int(info["tree"]["A"]), val_top1=float((Z.argmax(1) == yv).mean()))


def centroid_methods(y_used):
    Xs = [np.load(f"{D}/representations/{bb}/{NAME}_train.npy", mmap_mode="r") for bb in BBS]
    ct, cr = all_centroid_trees(Xs, y_used, K); C = np.asarray(cr["bb_mc"], np.float64); C = C / np.linalg.norm(C, axis=1, keepdims=True); S = C @ C.T; np.fill_diagonal(S, 0)
    return {"Centroid mean-centered UPGMA": (ct["bb_mc"], S), "Centroid mean-centered Ward": (ct["bb_mc_ward"], S), "Centroid plain UPGMA": (ct["bb_plain"], None)}


def select_pairs(L_dch, L_cen, refs):
    ks1, S1 = labs_stack(L_dch); ks2, S2 = labs_stack(L_cen); rng = np.random.default_rng(2027); used = set(); pairs = []; tries = 0
    while len(pairs) < 10 and tries < 10 ** 6:
        tries += 1; a, b = (int(v) for v in rng.choice(K, 2, replace=False))
        if a in used or b in used:
            continue
        cov = 0; ok = True
        for r in refs.values():
            pos = {int(l): i for i, l in enumerate(r["leaves"])}
            if a in pos and b in pos:
                cov += 1; ok &= r["truth"][pos[a]] != r["truth"][pos[b]]
        if cov == 0 or not ok:
            continue
        if lca(ks1, S1, a, b)[1] < K / 4 or lca(ks2, S2, a, b)[1] < K / 4:
            continue
        pairs.append((a, b)); used |= {a, b}
    rest = np.setdiff1d(np.arange(K), sorted(used)); H = int(np.random.default_rng(2028).choice(rest))
    return pairs, H, tries


if __name__ == "__main__":
    t0 = time.time(); assert frozen_check()["ok"]
    yt, yv = labels(); refs, pkeys, k_coarse = refs_and_keys()
    X, V = load_gpu("train"), load_gpu("val"); print(ds, "features", tuple(X.shape), f"{time.time() - t0:.0f}s", flush=True)
    yt_g = torch.from_numpy(yt).to(dev)
    cent_clean = centroid_methods(yt); print("clean centroids", f"{time.time() - t0:.0f}s", flush=True)
    # Clean seed 0 for pair selection
    idx, w, _ = targets(yt, CONDS[0], [], 0, 0)
    m = train_probe(X, torch.from_numpy(idx).to(dev), torch.from_numpy(w).float().to(dev), 0); Z0 = logits(m, V)
    L0, _, _ = run_softened_probe_v3(Z0, K)
    pairs, H, tries = select_pairs(L0, cent_clean["Centroid mean-centered UPGMA"][0], refs)
    sel = dict(pairs=pairs, H=H, tries=tries); json.dump(sel, open(f"{OUT}/{ds}_pairs.json", "w")); print("pairs", sel, flush=True)
    inj = set(sum(map(list, pairs), [])); runs = []; hits_clean = {}
    for cond in CONDS:
        for seed in (0, 1, 2):
            t = time.time(); idx, w, ylab = targets(yt, cond, pairs, H, seed)
            m = train_probe(X, torch.from_numpy(idx).to(dev), torch.from_numpy(w).float().to(dev), seed); Z = logits(m, V)
            cent = centroid_methods(ylab) if cond["kind"] == "hard" else cent_clean
            if cond["name"] == "soft0.2" and seed == 0:
                chk = centroid_methods(ylab); gate_cent = all(all(np.array_equal(chk[n][0][k], cent_clean[n][0][k]) for k in cent_clean[n][0]) for n in chk)
            T, meta = methods_from_outputs(Z, yv, cent)
            Pv = np.exp(Z / meta["tau"] - (Z / meta["tau"]).max(1, keepdims=True)); Pv /= Pv.sum(1, keepdims=True)
            manip = [dict(pair=[a, b], mean_P_B_on_A=float(Pv[yv == a, b].mean()), top1_A_to_B=int(((yv == a) & (Z.argmax(1) == b)).sum()), top1_B_to_A=int(((yv == b) & (Z.argmax(1) == a)).sum())) for a, b in pairs]
            rec = dict(cond=cond["name"], seed=seed, meta=meta, manipulation=manip, methods={})
            for nm, (L, M) in T.items():
                ks, S = labs_stack(L); hp = hitpairs(ks, S)
                if cond["name"] == "clean":
                    hits_clean[(nm, seed)] = hp
                excl = inj | ({H} if cond["kind"] in ("hub", "hubonly") else set())
                fh = [p for p in hp - hits_clean[(nm, seed)] if (p // K) not in excl and (p % K) not in excl]
                prs = []
                for a, b in pairs:
                    km, sz = lca(ks, S, a, b); prs.append(dict(pair=[a, b], k_merge=int(km), lca_size=int(sz), hit=bool(sz <= 5), merge_pct=float((km - 1) / (K - 1)), mat_pct=(pct(M, a, b) if M is not None else None)))
                Lh, _ = labels_at(L, k_coarse) if max(L) >= k_coarse else (L[max(L)], None)
                e = eval_refs(L, refs, pkeys)
                rec["methods"][nm] = dict(pairs=prs, false_hits=len(fh), cls_primary=float(e["primary"]), hub_cluster_frac=float((Lh == Lh[H]).mean()))
            runs.append(rec); print(cond["name"], seed, {n: (round(np.mean([p["hit"] for p in v["pairs"]]), 2), v["false_hits"], round(v["cls_primary"], 3)) for n, v in rec["methods"].items()}, f"{time.time() - t:.0f}s", flush=True)
    # primary endpoint (soft0.2): rank = matrix percentile, L2H = merge percentile
    def rank(m, p):
        return p["mat_pct"] if p["mat_pct"] is not None else p["merge_pct"]
    prim = {}
    sr = [r for r in runs if r["cond"] == "soft0.2"]
    d_dch = [rank("DCH", p) for r in sr for p in r["methods"]["DCH"]["pairs"]]
    for other in ("Mean-Prob", "Confusion-Sim", "L2H (softened)", "Centroid mean-centered UPGMA"):
        d_o = [rank(other, p) for r in sr for p in r["methods"][other]["pairs"]]; diff = np.array(d_dch) - np.array(d_o)
        try:
            wt = wilcoxon(diff, zero_method="zsplit"); p = float(wt.pvalue)
        except ValueError:
            p = 1.0
        prim[other] = dict(median_diff=float(np.median(diff)), mean_diff=float(diff.mean()), n=int(len(diff)), p_raw=p)
    from dch_v3.eval_stats import holm_bonferroni
    hb = holm_bonferroni({k: v["p_raw"] for k, v in prim.items()})
    for k in prim:
        prim[k]["p_holm"] = hb[k]
    out = dict(spec=__doc__, dataset=ds, selection=sel, gate_centroid_identical_soft=bool(gate_cent), runs=runs, primary_soft02=prim,
               frozen_check_end=frozen_check(), hardware=hardware(), seconds=time.time() - t0)
    json.dump(out, open(f"{OUT}/F3_{ds}_raw.json", "w"), indent=1, default=float); print("DONE", f"{time.time() - t0:.0f}s", flush=True)
