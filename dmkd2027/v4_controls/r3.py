"""R3a Centroid-Softmax + DCH, R3b true-label mask on iNaturalist21 and ScanNet200 (the ImageNet R3b part is in r_imnet.py).

R3a: per encoder l, cosine to the K l2-normalized class centroids (plain or mean-centered); gamma_l = 4 / Delta_s^(l) with
Delta_s = median over the calibration set (all queries if N <= 20000, else 20000 drawn with numpy default_rng(0), sorted) of
max_c s_ic - mean_c s_ic; P^(l) = softmax(gamma_l s); P = mean over encoders, renormalized; then Algorithm 1 from the top-1 mask
on (QI-micro, row-l2, active UPGMA, host inheritance). LOO queries use exact leave-one-out centroids (query removed from its
class mean and, for mean-centered, from the global mean). Matmuls run in fp32 with TF32 off; the rest in float64.
Usage: python r3.py r3a GPU | python r3.py r3b GPU
"""
import sys, os, json, time
import numpy as np
from common import *
from trees import *
import torch
from gpu_stream import accum

set_precision()
BBS = ("dinov2", "clipvitL14")


def l2_gpu(X, dev):
    U = torch.empty(X.shape, dtype=torch.float32, device=dev)
    for s in range(0, len(X), 65536):
        U[s:s + 65536] = torch.nn.functional.normalize(torch.from_numpy(np.array(X[s:s + 65536], np.float32, copy=True)).to(dev), dim=1)
    return U


class Enc:
    """Class statistics of one encoder on the training bank."""
    def __init__(self, Xtr, y, K, dev):
        self.dev = dev
        self.U = l2_gpu(Xtr, dev)
        self.y_t = torch.from_numpy(y).to(dev)
        self.N = len(y)
        self.K = K
        sums = torch.zeros((K, self.U.shape[1]), dtype=torch.float64, device=dev)
        for s in range(0, self.N, 65536):
            sums.index_add_(0, self.y_t[s:s + 65536], self.U[s:s + 65536].double())
        self.cnt = torch.bincount(self.y_t, minlength=K).double()
        self.mu = sums / self.cnt[:, None]
        self.xbar = sums.sum(0) / self.N
        self.mu32 = self.mu.float()
        self.mu2 = (self.mu ** 2).sum(1)
        self.mux = self.mu @ self.xbar
        self.xb2 = float((self.xbar ** 2).sum())
        self.mc = self.mu - self.xbar[None]
        self.mc_norm = self.mc.norm(dim=1)

    def scores(self, Uq, variant, yq=None):
        """s (B x K, float64). yq given -> exact leave-one-out (queries are training items)."""
        dot = (Uq @ self.mu32.T).double()
        B = len(Uq)
        r = torch.arange(B, device=self.dev)
        if variant == "plain":
            s = dot / self.mu2.sqrt()[None]
            if yq is not None:
                Ny = self.cnt[yq]; dy = dot[r, yq]
                num = (Ny * dy - 1.0) / (Ny - 1.0)
                n2 = (Ny ** 2 * self.mu2[yq] - 2.0 * Ny * dy + 1.0) / (Ny - 1.0) ** 2
                s[r, yq] = num / n2.sqrt()
            return s
        g = Uq.double() @ self.xbar
        if yq is None:
            return (dot - g[:, None]) / self.mc_norm[None]
        N = float(self.N)
        ux = (N * g - 1.0) / (N - 1.0)
        xb2 = (N ** 2 * self.xb2 - 2.0 * N * g + 1.0) / (N - 1.0) ** 2
        den2 = self.mu2[None] - 2.0 * (N * self.mux[None] - dot) / (N - 1.0) + xb2[:, None]
        s = (dot - ux[:, None]) / den2.sqrt()
        Ny = self.cnt[yq]; dy = dot[r, yq]
        uy = (Ny * dy - 1.0) / (Ny - 1.0)
        my2 = (Ny ** 2 * self.mu2[yq] - 2.0 * Ny * dy + 1.0) / (Ny - 1.0) ** 2
        myx = (Ny * N * self.mux[yq] - Ny * dy - N * g + 1.0) / ((Ny - 1.0) * (N - 1.0))
        s[r, yq] = (uy - ux) / (my2 - 2.0 * myx + xb2).sqrt()
        return s


def brute_check(Xtr, y, enc, variant, idx):
    """Recompute leave-one-out centroid cosines from scratch for a few queries (float64 numpy)."""
    U = np.asarray(Xtr, np.float64); U = U / np.linalg.norm(U, axis=1, keepdims=True)
    errs = []
    for i in idx:
        keep = np.ones(len(y), bool); keep[i] = False
        Uk, yk = U[keep], y[keep]
        mu = np.zeros((enc.K, U.shape[1])); np.add.at(mu, yk, Uk); mu /= np.bincount(yk, minlength=enc.K)[:, None]
        c = mu - Uk.mean(0)[None] if variant == "mc" else mu
        c = c / np.linalg.norm(c, axis=1, keepdims=True)
        s_bf = c @ U[i]
        s_fast = enc.scores(enc.U[i:i + 1], variant, enc.y_t[i:i + 1])[0].cpu().numpy()
        errs.append(float(np.abs(s_bf - s_fast).max()))
    return max(errs)


def run_cs(encs, Uqs, yq, variant, K, block=32768):
    """Centroid-Softmax probabilities streamed into DCH sufficient statistics."""
    Nq = len(Uqs[0]); dev = encs[0].dev
    cal = np.arange(Nq) if Nq <= 20000 else np.sort(np.random.default_rng(0).choice(Nq, size=20000, replace=False))
    deltas = []
    for e, Uq in zip(encs, Uqs):
        gaps = []
        for s in range(0, len(cal), 8192):
            ii = torch.from_numpy(cal[s:s + 8192]).to(dev)
            sc = e.scores(Uq[ii], variant, None if yq is None else yq[ii])
            gaps.append((sc.max(1).values - sc.mean(1)).cpu().numpy())
        deltas.append(float(np.median(np.concatenate(gaps))))
    gam = [KAPPA / d for d in deltas]
    acc = None; top1 = np.empty(Nq, np.int64)
    for s in range(0, Nq, block):
        e_ = min(s + block, Nq)
        Pf = None
        for e, Uq, g in zip(encs, Uqs, gam):
            sc = e.scores(Uq[s:e_], variant, None if yq is None else yq[s:e_])
            z = g * sc; z = z - z.max(1, keepdim=True).values
            P = torch.exp(z); P = P / P.sum(1, keepdim=True)
            Pf = P if Pf is None else Pf + P
        Pf = (Pf / len(encs)); Pf = (Pf / Pf.sum(1, keepdim=True)).cpu().numpy()
        Q, n, pi, z0 = accum(Pf, K)
        acc = [Q, n, pi, z0] if acc is None else [acc[0] + Q, acc[1] + n, acc[2] + pi, acc[3] + z0]
        top1[s:e_] = Pf.argmax(1)
    return dict(deltas=deltas, gammas=gam, Qsum=acc[0], n=acc[1], pi_sum=acc[2], zero_res_rows=acc[3], top1=top1)


def tree_record(st, K, bb_plain, eval_fn):
    t = time.time()
    tr = dch_from_stats(st["Qsum"], st["n"], st["pi_sum"], bb_plain=bb_plain)
    L = tr["L"]
    sizes = np.bincount(np.unique(L[2], return_inverse=True)[1])
    return dict(deltas=st["deltas"], gammas=st["gammas"], active=int(tr["tree"]["A"]), K=K, empties=int(tr["tree"]["empties"]),
                fallback_Q=int(tr["tree"]["fallback_Q"]), fallback_centroid=int(tr["tree"]["fallback_centroid"]),
                ipf=tr["ipf"], k2_max=int(sizes.max()), k2_sizes=sorted(sizes.tolist(), reverse=True), zero_res_rows=int(st["zero_res_rows"]),
                post_cache_seconds=time.time() - t, eval=eval_fn(L)), L


def r3a(gpu):
    from dch_v3 import centroid_representations, eval_refs
    import eval_h2 as EH
    dev = f"cuda:{gpu}"; out = dict(spec="R3a Centroid-Softmax + DCH (Algorithm 1 verbatim after the top-1 mask)", results={}, checks={})
    t0 = time.time()
    # ---------------- CIFAR-100 (50k LOO, and 10k validation queries)
    Xc = [np.load(f"{D}/representations/{bb}/cifar100_train.npy") for bb in BBS]
    yc = np.load(f"{D}/labels/cifar100_train.npy").astype(np.int64)
    Xcv = [np.load(f"{D}/representations/{bb}/cifar100_val.npy") for bb in BBS]
    par = EH.S.parents("cifar")
    refs_c = {"coarse": dict(leaves=np.arange(100), truth=par, k=20, induced=False)}
    reps_c = centroid_representations(Xc, yc, 100)
    encs = [Enc(X, yc, 100, dev) for X in Xc]
    yct = torch.from_numpy(yc).to(dev)
    for variant in ("plain", "mc"):
        out["checks"][f"cifar100_loo_bruteforce_maxabs_{variant}"] = max(brute_check(Xc[l], yc, encs[l], variant, [0, 777, 12345, 31337, 49999]) for l in range(2))
        ev = lambda L: dict(primary=eval_refs(L, refs_c)["primary"])
        st = run_cs(encs, [e.U for e in encs], yct, variant, 100)
        rec, _ = tree_record(st, 100, reps_c["bb_plain"], ev); rec["loo_top1_acc"] = float((st["top1"] == yc).mean())
        out["results"][f"cifar100|loo50k|{variant}"] = rec
        Uv = [l2_gpu(X, dev) for X in Xcv]
        st = run_cs(encs, Uv, None, variant, 100)
        rec, _ = tree_record(st, 100, reps_c["bb_plain"], ev)
        out["results"][f"cifar100|val10k|{variant}"] = rec
    del encs; torch.cuda.empty_cache()
    print("R3a CIFAR done", time.time() - t0, flush=True)
    # ---------------- ImageNet-1K (1.28M LOO and 50k validation)
    yt, yv = imnet_labels()
    Xi = [np.load(f"{D}/representations/{bb}/imagenet_train.npy", mmap_mode="r") for bb in BBS]
    Xiv = [np.load(f"{D}/representations/{bb}/imagenet_val.npy") for bb in BBS]
    reps_i = centroid_representations(Xi, yt, 1000)
    encs = [Enc(X, yt, 1000, dev) for X in Xi]
    ytt = torch.from_numpy(yt).to(dev)
    Uv = [l2_gpu(X, dev) for X in Xiv]
    for variant in ("plain", "mc"):
        stv = run_cs(encs, Uv, None, variant, 1000)
        leaf = stv["top1"]
        ev = lambda L: imnet_eval(L, leaf, yv)
        rec, _ = tree_record(stv, 1000, reps_i["bb_plain"], ev); rec["val_top1_acc"] = float((leaf == yv).mean())
        out["results"][f"imagenet|val50k|{variant}"] = rec
        st = run_cs(encs, [e.U for e in encs], ytt, variant, 1000)
        rec, _ = tree_record(st, 1000, reps_i["bb_plain"], ev); rec["loo_top1_acc"] = float((st["top1"] == yt).mean())
        out["results"][f"imagenet|loo1.28M|{variant}"] = rec
        print("R3a ImageNet", variant, time.time() - t0, flush=True)
    del encs, Uv; torch.cuda.empty_cache()
    # ---------------- iNaturalist21 (2.69M LOO; optional in the spec)
    yi = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
    Xn = [np.load(f"{D}/representations/{bb}/inat21_train.npy", mmap_mode="r") for bb in BBS]
    refs_n = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False) for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
    reps_n = centroid_representations(Xn, yi, 1103)
    np.save(f"{WORK}/inat_bb_plain.npy", reps_n["bb_plain"])
    np.savez(f"{WORK}/inat_reps.npz", **reps_n)
    encs = [Enc(X, yi, 1103, dev) for X in Xn]
    yit = torch.from_numpy(yi).to(dev)
    for variant in ("plain", "mc"):
        ev = lambda L: eval_refs(L, refs_n, ["order", "class", "phylum"])
        st = run_cs(encs, [e.U for e in encs], yit, variant, 1103)
        rec, _ = tree_record(st, 1103, reps_n["bb_plain"], ev); rec["loo_top1_acc"] = float((st["top1"] == yi).mean())
        out["results"][f"inat21|loo2.69M|{variant}"] = rec
        print("R3a iNat", variant, time.time() - t0, flush=True)
    out["hardware"] = hardware(); out["seconds"] = time.time() - t0
    dump(out, f"{WORK}/r3a.json")
    print("R3A_DONE", time.time() - t0, flush=True)


def r3b(gpu):
    from dch_v3 import eval_refs, run_dch_v3, cache_probs_gpu, fuse_probs, compute_delta_s, all_centroid_trees
    from dch_v3.core import suffstats
    import eval_h2 as EH
    dev = f"cuda:{gpu}"; out = dict(spec="R3b: mask the true label (h_i = y_i) instead of the predicted top-1 (h_i = argmax_c P_ic); same P, same QI-micro + row-l2 + UPGMA", results={})
    t0 = time.time()
    # ---------------- iNaturalist21 full LOO (sum and class-mean kernels), statistics from gpu_stream.py inat extras
    acc = {}
    for s in range(6):
        z = np.load(f"{WORK}/inat_loo_extras/shard_{s}of6.npz")
        for k in z.files:
            if k.startswith(("Q_", "n_", "pi_", "zero_res_")):
                acc[k] = acc.get(k, 0) + z[k]
    fro = {}
    for s in range(6):
        z = np.load(f"{TMP_INAT}/shard_{s}of6.npz")
        for k in z.files:
            fro[k] = fro.get(k, 0) + z[k]
    out["inat_reproducibility"] = {kern: dict(n_equal=bool(np.array_equal(acc[f"n_{kern}_argmax"], fro[f"n_{kern}"])),
                                               max_abs_diff_Q=float(np.abs(acc[f"Q_{kern}_argmax"] - fro[f"Q_{kern}"]).max())) for kern in ("sum", "mean")}
    refs_n = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False) for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
    bbp = np.load(f"{WORK}/inat_bb_plain.npy")
    ev = lambda L: eval_refs(L, refs_n, ["order", "class", "phylum"])
    for kern in ("sum", "mean"):
        for mask in ("argmax", "true"):
            rec, _ = tree_record(dict(Qsum=acc[f"Q_{kern}_{mask}"], n=acc[f"n_{kern}_{mask}"], pi_sum=acc[f"pi_{kern}_{mask}"],
                                      zero_res_rows=int(acc[f"zero_res_{kern}_{mask}"]), deltas=None, gammas=None), 1103, bbp, ev)
            out["results"][f"inat21|{kern}|{'predicted_top1' if mask == 'argmax' else 'true_label'}"] = rec
    print("R3b iNat done", time.time() - t0, flush=True)
    # ---------------- ScanNet200 (3D, single t-FCW encoder, LOO)
    d = EH.dataset("scannet200")
    X = d["X"]["tfcw"][0]; y = d["y"].astype(np.int64); K = d["K"]
    refs = {}
    for r in ("wordnet", "nyu40"):
        par = np.asarray(d["refs"][r], dtype=np.int64); ok = par >= 0
        refs[r] = dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(par[ok].max() + 1), induced=True)
    _, creps = all_centroid_trees([X], y, K)
    delta = compute_delta_s(X, X, loo=True, device=dev)
    L_ref, P_used, info = run_dch_v3([X], [X], y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=creps["bb_plain"], precomputed_deltas=[delta])
    out["scannet200_reference_dch"] = dict(kernel_used=info["kernel_used"], empty_sum_rate=info["empty_sum_rate"], active=int(info["tree"]["A"]),
                                           primary=eval_refs(L_ref, refs, ["wordnet"])["primary"], per_ref=eval_refs(L_ref, refs)["per_ref"], delta=delta, gamma=KAPPA / delta)
    ev3 = lambda L: dict(primary=eval_refs(L, refs, ["wordnet"])["primary"], per_ref=eval_refs(L, refs)["per_ref"])
    Ps = {"mean": P_used if info["kernel_used"] == "mean" else fuse_probs([cache_probs_gpu(X, X, y, KAPPA / delta, K, kernel="mean", loo=True, device=dev)]),
          "sum": fuse_probs([cache_probs_gpu(X, X, y, KAPPA / delta, K, kernel="sum", loo=True, device=dev)])}
    for kern, P in Ps.items():
        for mask in ("argmax", "true"):
            Qsum, n, pi_sum, _, ssi = suffstats(P, K, hard=(None if mask == "argmax" else y))
            rec, _ = tree_record(dict(Qsum=Qsum, n=n, pi_sum=pi_sum, zero_res_rows=ssi["zero_res_rows"], deltas=[delta], gammas=[KAPPA / delta]), K, creps["bb_plain"], ev3)
            out["results"][f"scannet200|{kern}|{'predicted_top1' if mask == 'argmax' else 'true_label'}"] = rec
    out["imagenet"] = json.load(open(f"{WORK}/r3b_imagenet.json"))
    out["hardware"] = hardware(); out["seconds"] = time.time() - t0
    dump(out, f"{WORK}/r3b.json")
    print("R3B_DONE", time.time() - t0, flush=True)


if __name__ == "__main__":
    {"r3a": r3a, "r3b": r3b}[sys.argv[1]](int(sys.argv[2]))
