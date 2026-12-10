"""F7: query-bank class-proportion shift on ImageNet-1K, extending v3_runs/exp3_mismatch_and_3d.py sections (2) and (3)
with the same banks, seeds and query draws, and adding Mean-Prob and the LOO condition.
(a) exponentially imbalanced bank (500 -> 10 per class, rng 700+seed, 5 seeds; = Table 3B banks), LOO queries from the bank
(b) same banks, the uniform 50k validation queries (= Table 3B); gate: QI-micro / Global-Prior / Raw reproduce exp3
(c) full balanced bank, validation queries resampled by 4 regimes x 5 seeds (rng 9000+seed; = exp3 section 3)
Methods: QI-micro (DCH), Global-Prior, Raw (unscaled), Mean-Prob (rows by the queries' true labels), at kappa=4 with the
sum and mean kernels and with the frozen switch rule. Usage: python f7_shift.py GPU
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls")
import numpy as np
from common import *
from trees import *
from dch_v3.core import run_dch_from_P
from dch_v3 import compute_delta_s, cache_probs_gpu, fuse_probs, eval_refs
import imeval as I
set_precision()
OUT = f"{W}/final_round/F7"; os.makedirs(OUT, exist_ok=True)
gpu = int(sys.argv[1]); dev = f"cuda:{gpu}"; K = 1000
refs = {r: dict(leaves=I.REFS[r][0], truth=I.REFS[r][1], k=k, induced=(r != "artifact_organism")) for r, k in I.KREF.items()}
k6 = list(I.KREF); k5 = [r for r in k6 if r != "artifact_organism"]


def sc(L):
    per = eval_refs(L, refs, k6)["per_ref"]; ao = float(per["artifact_organism"])
    return dict(mean5=float(np.mean([per[r] for r in k5])), mean6=float(np.mean([per[r] for r in k6])), AO=ao, collapsed_AO=bool(ao < 0.5))


def methods(P, yq):
    out = {}
    for nl in ("QI-micro", "Global-Prior", "Raw"):
        L, inf = run_dch_from_P(P, K, null=nl, scaling=("unscaled" if nl == "Raw" else "row-L2")); out[nl] = dict(**sc(L), A=int(inf["tree"]["A"]))
    Mb = np.zeros((K, K)); np.add.at(Mb, yq, P.astype(np.float64)); Mb /= np.maximum(np.bincount(yq, minlength=K), 1)[:, None]; np.fill_diagonal(Mb, 0)
    out["Mean-Prob"] = sc(labels_from_Z(sim_upgma_Z(Mb), K))
    return out


if __name__ == "__main__":
    t0 = time.time(); assert frozen_check()["ok"]
    Xd_tr = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r"); Xc_tr = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
    Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy"); Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
    yt, yv = imnet_labels(); cls_idx = [np.flatnonzero(yt == c) for c in range(K)]
    res = dict(spec=__doc__, a_loo=[], b_val=[], c_streams={})
    for seed in range(5):
        rng = np.random.default_rng(700 + seed); perm = rng.permutation(K)
        counts = np.round(500.0 * (10.0 / 500.0) ** (np.arange(K) / (K - 1))).astype(int); idx = []
        for rank, c in enumerate(perm):
            idx.append(rng.choice(cls_idx[c], size=min(counts[rank], len(cls_idx[c])), replace=False))
        idx = np.sort(np.concatenate(idx)); Xdm = np.array(Xd_tr[idx], np.float32, copy=True); Xcm = np.array(Xc_tr[idx], np.float32, copy=True); ym = yt[idx]
        for qname, (Qd, Qc, yq, loo) in (("b_val", (Xd_va, Xc_va, yv, False)), ("a_loo", (Xdm, Xcm, ym, True))):
            dd = compute_delta_s(Qd, Xdm, loo=loo, device=dev); dc = compute_delta_s(Qc, Xcm, loo=loo, device=dev); rec = dict(seed=seed, M=int(len(ym)), deltas=[dd, dc], settings={})
            Pk = {}
            for kern in ("sum", "mean"):
                Pk[kern] = fuse_probs([cache_probs_gpu(Qd, Xdm, ym, 4.0 / dd, K, kernel=kern, loo=loo, device=dev), cache_probs_gpu(Qc, Xcm, ym, 4.0 / dc, K, kernel=kern, loo=loo, device=dev)])
                rec["settings"][f"{kern}_k4"] = methods(Pk[kern], yq)
            er = float((np.bincount(Pk["sum"].argmax(1), minlength=K) == 0).mean()); rec["empty_sum_rate"] = er; rec["switch_kernel"] = "mean" if er > 0.05 else "sum"
            rec["settings"]["switch_k4"] = rec["settings"][f"{rec['switch_kernel']}_k4"]
            res[qname].append(rec); print(qname, seed, rec["switch_kernel"], {s: {m: (round(v["mean5"], 3), v["collapsed_AO"]) for m, v in d.items()} for s, d in rec["settings"].items()}, round(time.time() - t0), flush=True)
    dd = compute_delta_s(Xd_va, Xd_tr, loo=False, device=dev); dc = compute_delta_s(Xc_va, Xc_tr, loo=False, device=dev)
    Pv = fuse_probs([cache_probs_gpu(Xd_va, Xd_tr, yt, 4.0 / dd, K, kernel="sum", loo=False, device=dev), cache_probs_gpu(Xc_va, Xc_tr, yt, 4.0 / dc, K, kernel="sum", loo=False, device=dev)])
    val_cls_idx = [np.flatnonzero(yv == c) for c in range(K)]; ao_map = dict(zip(I.REFS["artifact_organism"][0].tolist(), I.REFS["artifact_organism"][1].tolist()))
    for regime in ("zipf_1.0", "zipf_1.5", "ao_skew_10x", "head_50_20x"):
        res["c_streams"][regime] = []
        for seed in range(5):
            rng = np.random.default_rng(9000 + seed)
            if regime.startswith("zipf"):
                a = float(regime.split("_")[1]); perm = rng.permutation(K); w = np.zeros(K); w[perm] = 1.0 / (np.arange(1, K + 1) ** a)
            elif regime == "ao_skew_10x":
                w = np.array([10.0 if ao_map.get(c, 0) == 1 else 1.0 for c in range(K)])
            else:
                head = set(rng.choice(K, size=50, replace=False).tolist()); w = np.array([20.0 if c in head else 1.0 for c in range(K)])
            w /= w.sum(); q_cls = rng.choice(K, size=50000, replace=True, p=w); q_idx = np.array([val_cls_idx[c][rng.integers(0, len(val_cls_idx[c]))] for c in q_cls])
            rec = dict(seed=seed, ao_weight_on=("organism=1" if regime == "ao_skew_10x" else None), **methods(Pv[q_idx], yv[q_idx])); res["c_streams"][regime].append(rec)
        print(regime, {m: (round(np.mean([r[m]["mean5"] for r in res["c_streams"][regime]]), 3), sum(r[m]["collapsed_AO"] for r in res["c_streams"][regime])) for m in ("QI-micro", "Global-Prior", "Raw", "Mean-Prob")}, flush=True)
    res.update(frozen_check_end=frozen_check(), hardware=hardware(), seconds=time.time() - t0)
    json.dump(res, open(f"{OUT}/F7_raw.json", "w"), indent=1, default=float); print("DONE", round(time.time() - t0), flush=True)
