"""F1 + F2 + F6(forced kernel) on the 12 benchmarks whose LOO cache fits in one GPU pass (all but ImageNet-1K and
iNaturalist21, which use f_stream.py). Per benchmark, with the frozen kappa=4 composite rule:
  DCH            run_dch_v3(Xs, Xs, y, K, loo=True) -> L, P_used (gate: equals V4 r5_trees14 DCH Class-NMI)
  M1 Mean-Prob   Mbar_ab = mean_{i: y_i=a} P_used[i, b], zero diagonal, sim_upgma_Z (V4 R1 definition)
  M2 Cache+L2H   small_main.l2h_steps(P_used) (P as logits, primary);  M3 l2h_steps(log(P_used + 1e-12))
  F2             Centroid-Softmax + DCH (v4_controls/r3.py Enc/run_cs, exact LOO centroids), plain and mean-centered
  F6             DCH with the kernel forced to sum and to mean, and the empty-source rate of the fused sum kernel
Inference: paired joint class bootstrap (dch_v3.joint_class_bootstrap, B=1000, seed 0, BCa); Holm within benchmark over
{M1, M2, F2 mean-centered}. Tree metrics (Table 6B): DP and normalised Dasgupta on the DCH active leaves, as r5_trees14.
Usage: python f12_sets.py GPU name[,name...]
"""
import sys, os, json, time, pickle
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls")
import numpy as np, torch
from common import *
from trees import *
import r5_trees14 as R5
import r3 as R3
import small_main as SM
from dch_v3 import run_dch_v3, all_centroid_trees, eval_refs, joint_class_bootstrap
from dch_v3.core import run_dch_from_P
from dch_v3.eval_stats import holm_bonferroni
set_precision()
OUT = f"{W}/final_round/F12"; os.makedirs(OUT, exist_ok=True)


def load(name):
    if name in ("domainnet", "nabirds", "dbpedia"):
        return R5.load_confirmation(name)
    import exp1_exploratory_kappas as E1
    Xs, y, K, refs, pkeys, _ = E1.load_dataset(name); return Xs, y, K, refs, pkeys


def mean_prob_tree(P, y, K):
    Mb = np.zeros((K, K)); np.add.at(Mb, y, P.astype(np.float64)); Mb /= np.maximum(np.bincount(y, minlength=K), 1)[:, None]; np.fill_diagonal(Mb, 0)
    return labels_from_Z(sim_upgma_Z(Mb), K)


def tree_metrics(trees, refs, pkeys, act):
    out = {}
    for r in pkeys:
        lv = np.asarray(refs[r]["leaves"]); tr = np.asarray(refs[r]["truth"]); keep = act[lv]
        res = {m: sweep_metrics(L, lv[keep], tr[keep]) for m, L in trees.items()}
        rnd = np.array([res[f"Random_s{s}"]["dasgupta"] for s in range(10)]); orc = res["DCH"]["dasgupta_oracle"]
        for m in res:
            res[m]["dasgupta_norm"] = (res[m]["dasgupta"] - orc) / (rnd.mean() - orc)
        out[r] = res
    return {m: dict(dp=float(np.mean([out[r][m]["dp"] for r in pkeys])), dasgupta_norm=float(np.mean([out[r][m]["dasgupta_norm"] for r in pkeys]))) for m in trees}


def run(name, gpu):
    dev = f"cuda:{gpu}"; t0 = time.time(); rec = dict(name=name, seconds={})
    Xs, y, K, refs, pkeys = load(name); y = np.asarray(y, np.int64)
    ct, creps = all_centroid_trees(Xs, y, K)
    t = time.time(); L, P, info = run_dch_v3(Xs, Xs, y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=creps["bb_plain"]); rec["seconds"]["dch_cache"] = time.time() - t
    rec.update(K=int(K), kernel=info["kernel_used"], empty_sum_rate=float(info["empty_sum_rate"]), gammas=info["gammas"], deltas=info["deltas"])
    T = {"DCH": L}
    t = time.time(); T["M1 Mean-Prob"] = mean_prob_tree(P, y, K); rec["seconds"]["M1"] = time.time() - t
    t = time.time(); T["M2 Cache+L2H (P)"] = SM.steps_labels(SM.l2h_steps(P.astype(np.float64)), K); rec["seconds"]["M2"] = time.time() - t
    t = time.time(); T["M3 Cache+L2H (log P)"] = SM.steps_labels(SM.l2h_steps(np.log(P.astype(np.float64) + 1e-12)), K); rec["seconds"]["M3"] = time.time() - t
    # F6 forced kernels (P of the other kernel recomputed with the same deltas)
    for kern in ("sum", "mean"):
        if kern == info["kernel_used"]:
            T[f"F6 DCH forced {kern}"] = L; continue
        from dch_v3.core import cache_probs_gpu, fuse_probs
        Pk = fuse_probs([cache_probs_gpu(X, X, y, g, K, kernel=kern, loo=True, device=dev) for X, g in zip(Xs, info["gammas"])])
        T[f"F6 DCH forced {kern}"] = run_dch_from_P(Pk, K, centroids_bb_plain=creps["bb_plain"])[0]
        rec[f"F6_empty_rate_{kern}"] = float((np.bincount(Pk.argmax(1), minlength=K) == 0).mean())
    # F2 centroid softmax
    encs = [R3.Enc(X, y, K, dev) for X in Xs]; yt_t = torch.from_numpy(y).to(dev)
    rec["F2_bruteforce_maxabs"] = {v: max(R3.brute_check(Xs[l], y, encs[l], v, [0, len(y) // 2, len(y) - 1]) for l in range(len(Xs))) for v in ("plain", "mc")}
    for v in ("plain", "mc"):
        t = time.time(); st = R3.run_cs(encs, [e.U for e in encs], yt_t, v, K)
        tr = dch_from_stats(st["Qsum"], st["n"], st["pi_sum"], bb_plain=creps["bb_plain"]); T[f"F2 Centroid-Softmax+DCH ({v})"] = tr["L"]
        rec["seconds"][f"F2_{v}"] = time.time() - t; rec[f"F2_{v}_active"] = int(tr["tree"]["A"]); rec[f"F2_{v}_deltas"] = st["deltas"]
    del encs; torch.cuda.empty_cache()
    rec["class_nmi_primary"] = {m: float(eval_refs(Lm, refs, pkeys)["primary"]) for m, Lm in T.items()}
    try:
        v4 = json.load(open(f"{WORK}/r5_trees14.json"))["benchmarks"][name]["class_nmi_primary"]["DCH"]
    except Exception as e:
        v4 = None
    rec["gate_dch_equals_v4"] = dict(v4=v4, now=rec["class_nmi_primary"]["DCH"], ok=(v4 is not None and abs(v4 - rec["class_nmi_primary"]["DCH"]) < 5e-4))
    boot = {m: joint_class_bootstrap(L, T[m], refs, K, pkeys, B=1000, seed=0) for m in ("M1 Mean-Prob", "M2 Cache+L2H (P)", "M3 Cache+L2H (log P)", "F2 Centroid-Softmax+DCH (plain)", "F2 Centroid-Softmax+DCH (mc)")}
    hb = holm_bonferroni({m: boot[m]["p_raw"] for m in ("M1 Mean-Prob", "M2 Cache+L2H (P)", "F2 Centroid-Softmax+DCH (mc)")})
    for m in boot:
        boot[m]["p_holm3"] = hb.get(m)
    rec["bootstrap_dch_minus"] = boot
    act = np.bincount(P.argmax(1), minlength=K) > 0
    tt = {m: T[m] for m in ("DCH", "M1 Mean-Prob", "M2 Cache+L2H (P)", "F2 Centroid-Softmax+DCH (mc)")}
    for sd in range(10):
        tt[f"Random_s{sd}"] = random_tree_labels(K, sd)
    rec["tree_metrics"] = {m: v for m, v in tree_metrics(tt, refs, pkeys, act).items() if not m.startswith("Random")}
    rec["seconds"]["total"] = time.time() - t0
    with open(f"{OUT}/{name}_trees.pkl", "wb") as f:
        pickle.dump(dict(trees=T, refs=refs, pkeys=pkeys), f)
    json.dump(rec, open(f"{OUT}/{name}.json", "w"), indent=1, default=float)
    print("DONE", name, json.dumps(rec["class_nmi_primary"]), rec["gate_dch_equals_v4"], round(time.time() - t0), flush=True)


if __name__ == "__main__":
    assert frozen_check()["ok"]
    gpu = int(sys.argv[1])
    for nm in sys.argv[2].split(","):
        run(nm, gpu)
