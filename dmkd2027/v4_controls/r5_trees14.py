"""R5.3: tree-level metrics on all 14 benchmarks for DCH, mean-centered centroid (UPGMA and Ward), Raw, Global-Prior, and
10 uniform random binary trees (seeds 0-9). DP(A) and Dasgupta cost are computed on each primary reference restricted to the
DCH active set A (the paper's DP(A) leaf set), and also on all reference leaves.
Usage: python r5_trees14.py trees GPU    (builds and saves the trees; GPU for the kappa=4 caches)
       python r5_trees14.py metrics NPROC
"""
import sys, os, json, time, pickle
import numpy as np
from common import *
from trees import *

sys.path.insert(0, f"{W}/v3_runs")
BENCH = ["domainnet", "nabirds", "dbpedia", "imagenet1k_full", "cifar100", "cub200", "inat21_full", "places365", "aircraft",
         "wos", "20ng", "shapenet55", "modelnet40", "scannet200"]
OUTD = f"{WORK}/r5_trees"
os.makedirs(OUTD, exist_ok=True)


def load_confirmation(name):
    FZ = FROZEN
    if name == "dbpedia":
        Dd = f"{FZ}/data/dbpedia"; meta = json.load(open(f"{Dd}/meta.json"))
        Xs = [np.load(f"{Dd}/bge_train.npy"), np.load(f"{Dd}/e5_train.npy")]; y = np.load(f"{Dd}/train_y.npy"); K = meta["K"]
        refs = {"L1_9": dict(leaves=np.arange(K), truth=np.load(f"{Dd}/par_l1.npy"), k=meta["K_l1"], induced=False),
                "L2_70": dict(leaves=np.arange(K), truth=np.load(f"{Dd}/par_l2.npy"), k=meta["K_l2"], induced=False)}
        return Xs, y.astype(np.int64), K, refs, ["L1_9", "L2_70"]
    if name == "nabirds":
        Dd = f"{FZ}/data/nabirds"; meta = json.load(open(f"{Dd}/meta.json"))
        Xs = [np.load(f"{Dd}/dinov2_train.npy"), np.load(f"{Dd}/clip_train.npy")]; y = np.load(f"{Dd}/train_y.npy"); K = meta["K"]
        refs = {"depth1_22": dict(leaves=np.arange(K), truth=np.load(f"{Dd}/par_depth1.npy"), k=meta["groups"]["depth1"], induced=False),
                "depth2_228": dict(leaves=np.arange(K), truth=np.load(f"{Dd}/par_depth2.npy"), k=meta["groups"]["depth2"], induced=False)}
        return Xs, y.astype(np.int64), K, refs, ["depth1_22", "depth2_228"]
    if name == "domainnet":
        Dd = f"{FZ}/data/domainnet"; meta = json.load(open(f"{Dd}/meta.json"))
        Xs = [np.load(f"{Dd}/dinov2_train.npy"), np.load(f"{Dd}/clip_train.npy")]; y = np.load(f"{Dd}/train_y.npy"); K = meta["K"]; p = meta["primary"]
        refs = {"divisions_24_343": dict(leaves=np.array(p["leaves"]), truth=np.array(p["truth"]), k=p["k"], induced=False)}
        return Xs, y.astype(np.int64), K, refs, ["divisions_24_343"]
    raise ValueError(name)


def build(name, gpu):
    from dch_v3 import run_dch_v3, all_centroid_trees, eval_refs
    from dch_v3.core import run_dch_from_P
    dev = f"cuda:{gpu}"; t = time.time()
    rec = dict(name=name)
    if name == "imagenet1k_full":
        refs, k6, k5 = imnet_refs(); pkeys = k5; K = 1000
        st = {}
        for s in range(8):
            z = np.load(f"{WORK}/imnet_loo_clean/shard_{s}of8.npz")
            for k in ("Q_sum_argmax", "n_sum_argmax", "pi_sum_argmax"):
                st[k] = st.get(k, 0) + z[k]
        zt = np.load(f"{WORK}/imnet_trees_for_r5.npz")
        Lc = {"mc": labels_from_Z(zt["Z_bb_mc"], K), "mc_ward": labels_from_Z(zt["Z_bb_mc_ward"], K)}
        Q, n, pi = st["Q_sum_argmax"], st["n_sum_argmax"], st["pi_sum_argmax"]; kernel = "sum"
        bbp = None
    elif name == "inat21_full":
        refs = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False) for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
        pkeys = ["order", "class", "phylum"]; K = 1103
        st = {}
        for s in range(6):
            z = np.load(f"{WORK}/inat_loo_clean/shard_{s}of6.npz")
            for k in z.files:
                if k.startswith(("Q_", "n_", "pi_")):
                    st[k] = st.get(k, 0) + z[k]
        rec["empty_sum_rate"] = float((st["n_sum_argmax"] == 0).mean())
        kernel = "mean" if rec["empty_sum_rate"] > 0.05 else "sum"
        Q, n, pi = st[f"Q_{kernel}_argmax"], st[f"n_{kernel}_argmax"], st[f"pi_{kernel}_argmax"]
        reps = dict(np.load(f"{WORK}/inat_reps.npz")); bbp = reps["bb_plain"]
        CZ = centroid_Zs(reps)
        Lc = {"mc": labels_from_Z(CZ["bb_mc"], K), "mc_ward": labels_from_Z(CZ["bb_mc_ward"], K)}
    if name in ("imagenet1k_full", "inat21_full"):
        if bbp is None:
            bbp = None
        trees = {"DCH": dch_from_stats(Q, n, pi, bb_plain=bbp)["L"],
                 "Raw": dch_from_stats(Q, n, pi, null="Raw", scaling="unscaled", bb_plain=bbp)["L"],
                 "Global-Prior": dch_from_stats(Q, n, pi, null="Global-Prior", scaling="row-L2", bb_plain=bbp)["L"]}
        act = n > 0
    else:
        if name in ("domainnet", "nabirds", "dbpedia"):
            Xs, y, K, refs, pkeys = load_confirmation(name)
        else:
            import exp1_exploratory_kappas as E1
            Xs, y, K, refs, pkeys, _ = E1.load_dataset(name)
        ct, creps = all_centroid_trees(Xs, y, K)
        L, P_used, info = run_dch_v3(Xs, Xs, y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=creps["bb_plain"])
        trees = {"DCH": L,
                 "Raw": run_dch_from_P(P_used, K, null="Raw", scaling="unscaled", centroids_bb_plain=creps["bb_plain"])[0],
                 "Global-Prior": run_dch_from_P(P_used, K, null="Global-Prior", scaling="row-L2", centroids_bb_plain=creps["bb_plain"])[0]}
        Lc = {"mc": ct["bb_mc"], "mc_ward": ct["bb_mc_ward"]}
        kernel = info["kernel_used"]; act = np.bincount(P_used.argmax(1), minlength=K) > 0
        rec.update(gammas=info["gammas"], empty_sum_rate=info["empty_sum_rate"])
    trees.update(Lc)
    for sd in range(10):
        trees[f"Random_s{sd}"] = random_tree_labels(K, sd)
    rec.update(K=int(K), kernel=kernel, active=int(act.sum()), primary_keys=list(pkeys),
               class_nmi_primary={m: eval_refs(trees[m], refs, pkeys)["primary"] for m in ("DCH", "mc", "mc_ward", "Raw", "Global-Prior")},
               build_seconds=time.time() - t)
    with open(f"{OUTD}/{name}.pkl", "wb") as f:
        pickle.dump(dict(rec=rec, refs=refs, pkeys=pkeys, act=act, trees=trees), f)
    print("BUILT", name, json.dumps(rec["class_nmi_primary"]), round(time.time() - t, 1), flush=True)


def metrics_one(name):
    with open(f"{OUTD}/{name}.pkl", "rb") as f:
        b = pickle.load(f)
    refs, pkeys, act, trees = b["refs"], b["pkeys"], b["act"], b["trees"]
    out = dict(b["rec"]); out["per_ref"] = {}
    for r in pkeys:
        lv = np.asarray(refs[r]["leaves"]); tr = np.asarray(refs[r]["truth"])
        keep = act[lv]
        res = {}
        for m, L in trees.items():
            res[m] = dict(active=sweep_metrics(L, lv[keep], tr[keep]), all_leaves=sweep_metrics(L, lv, tr))
        for scope in ("active", "all_leaves"):
            rnd = np.array([res[f"Random_s{s}"][scope]["dasgupta"] for s in range(10)])
            orc = res["DCH"][scope]["dasgupta_oracle"]
            for m in res:
                res[m][scope]["dasgupta_norm"] = (res[m][scope]["dasgupta"] - orc) / (rnd.mean() - orc)
        out["per_ref"][r] = res
    summ = {}
    for m in ["DCH", "mc", "mc_ward", "Raw", "Global-Prior"] + [f"Random_s{s}" for s in range(10)]:
        summ[m] = {scope: dict(dp=float(np.mean([out["per_ref"][r][m][scope]["dp"] for r in pkeys])),
                               dp_root=float(np.mean([out["per_ref"][r][m][scope]["dp_root"] for r in pkeys])),
                               dasgupta_norm=float(np.mean([out["per_ref"][r][m][scope]["dasgupta_norm"] for r in pkeys])))
                   for scope in ("active", "all_leaves")}
    rs = {scope: dict(dp_mean=float(np.mean([summ[f"Random_s{s}"][scope]["dp"] for s in range(10)])),
                      dp_sd=float(np.std([summ[f"Random_s{s}"][scope]["dp"] for s in range(10)], ddof=1)),
                      dasgupta_norm_mean=float(np.mean([summ[f"Random_s{s}"][scope]["dasgupta_norm"] for s in range(10)])),
                      dasgupta_norm_sd=float(np.std([summ[f"Random_s{s}"][scope]["dasgupta_norm"] for s in range(10)], ddof=1)))
          for scope in ("active", "all_leaves")}
    out["summary"] = {m: summ[m] for m in ["DCH", "mc", "mc_ward", "Raw", "Global-Prior"]}
    out["summary"]["Random (10 seeds)"] = rs
    return name, out


if __name__ == "__main__":
    if sys.argv[1] == "trees":
        gpu = int(sys.argv[2])
        for nm in (sys.argv[3].split(",") if len(sys.argv) > 3 else BENCH):
            build(nm, gpu)
    else:
        from multiprocessing import Pool
        with Pool(int(sys.argv[2])) as p:
            res = dict(p.map(metrics_one, BENCH, chunksize=1))
        dump(dict(benchmarks=res, definition=sweep_metrics.__doc__), f"{WORK}/r5_trees14.json")
        print("R5_TREES_DONE", flush=True)
