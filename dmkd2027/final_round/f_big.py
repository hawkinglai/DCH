"""F1, F2, F5, F6 for ImageNet-1K and iNaturalist21 from the f_stream.py shards (same definitions as f12_sets.py).
Gates: fused DCH equals the frozen Table 5 value (ImageNet 5-ref .817, iNat .768); F2 equals V4 R3a LOO values.
Usage: python f_big.py {imnet|inat} GPU
"""
import sys, os, json, time, glob
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np, torch
from common import *
from trees import *
import r3 as R3
import small_main as SM
from dch_v3 import all_centroid_trees, eval_refs, joint_class_bootstrap
from dch_v3.eval_stats import holm_bonferroni
from f12_sets import tree_metrics
set_precision()
ds, gpu = sys.argv[1], int(sys.argv[2]); dev = f"cuda:{gpu}"; OUT = f"{W}/final_round/FBIG"; os.makedirs(OUT, exist_ok=True)
SR = f"{W}/final_round/stream/{ds}"; BBS = ("dinov2", "clipvitL14")
t0 = time.time(); assert frozen_check()["ok"]
if ds == "imnet":
    K = 1000; y = imnet_labels()[0]; refs, k6, pkeys = imnet_refs(); nsh = 8; used = "sum"; name = "imagenet"
else:
    K = 1103; y = np.load(f"{W2}/inat_yt.npy").astype(np.int64); nsh = 6; used = "mean"; name = "inat21"
    refs = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False) for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}; pkeys = ["order", "class", "phylum"]
st = {}
for s in range(nsh):
    z = np.load(f"{SR}/stats_{s}of{nsh}.npz")
    for k in z.files:
        if k.startswith(("Q_", "n_", "pi_")):
            st[k] = st.get(k, 0) + z[k]
Xs = [np.load(f"{D}/representations/{bb}/{name}_train.npy", mmap_mode="r") for bb in BBS]
ct, creps = all_centroid_trees(Xs, y, K); bbp = creps["bb_plain"]
rec = dict(name=ds, K=K, kernel_used=used, seconds={})
def tree(key, null="QI-micro", scaling="row-L2", bp=bbp):
    return dch_from_stats(st[f"Q_{key}"], st[f"n_{key}"], st[f"pi_{key}"], null=null, scaling=scaling, bb_plain=bp)["L"]
T = {"DCH": tree(f"fused_{used}")}
T["F6 DCH forced sum"] = tree("fused_sum"); T["F6 DCH forced mean"] = tree("fused_mean")
rec["empty_rate"] = {k[2:]: float((st[k] == 0).mean()) for k in st if k.startswith("n_")}
# F1 from the saved fused P
t = time.time(); Ps = [np.load(f"{SR}/P_{used}_{s}of{nsh}.npy", mmap_mode="r") for s in range(nsh)]
Mb = np.zeros((K, K)); off = 0
for P in Ps:
    for a in range(0, len(P), 200000):
        blk = np.asarray(P[a:a + 200000], np.float64); np.add.at(Mb, y[off + a: off + a + len(blk)], blk)
    off += len(P)
assert off == len(y)
Mb /= np.bincount(y, minlength=K)[:, None]; np.fill_diagonal(Mb, 0); T["M1 Mean-Prob"] = labels_from_Z(sim_upgma_Z(Mb), K); rec["seconds"]["M1"] = time.time() - t
Pall = np.concatenate([np.asarray(P, np.float64) for P in Ps])
t = time.time(); T["M2 Cache+L2H (P)"] = SM.steps_labels(SM.l2h_steps(Pall.copy()), K); rec["seconds"]["M2"] = time.time() - t
np.log(Pall + 1e-12, out=Pall); t = time.time(); T["M3 Cache+L2H (log P)"] = SM.steps_labels(SM.l2h_steps(Pall), K); rec["seconds"]["M3"] = time.time() - t
del Pall
# F2 centroid softmax (exact LOO), as V4 R3a
encs = [R3.Enc(X, y, K, dev) for X in Xs]; yt_t = torch.from_numpy(y).to(dev)
for v in ("plain", "mc"):
    t = time.time(); s2 = R3.run_cs(encs, [e.U for e in encs], yt_t, v, K)
    T[f"F2 Centroid-Softmax+DCH ({v})"] = dch_from_stats(s2["Qsum"], s2["n"], s2["pi_sum"], bb_plain=bbp)["L"]; rec["seconds"][f"F2_{v}"] = time.time() - t
del encs; torch.cuda.empty_cache()
# F5 single encoder: own switch from that encoder's sum-kernel empty rate
rec["F5"] = {}
for l, bb in enumerate(BBS):
    er = float((st[f"n_{bb}_sum"] == 0).mean()); kern = "mean" if er > 0.05 else "sum"
    ct1, cr1 = all_centroid_trees([Xs[l]], y, K)
    T1 = {"DCH": tree(f"{bb}_{kern}", bp=cr1["bb_plain"]), "plain UPGMA": ct1["bb_plain"], "mean-centered UPGMA": ct1["bb_mc"], "mean-centered Ward": ct1["bb_mc_ward"]}
    rec["F5"][bb] = dict(kernel=kern, empty_sum_rate=er, cls={m: float(eval_refs(L, refs, pkeys)["primary"]) for m, L in T1.items()},
                         k2max={m: int(np.bincount(np.unique(L[2], return_inverse=True)[1]).max()) for m, L in T1.items()})
rec["class_nmi_primary"] = {m: float(eval_refs(L, refs, pkeys)["primary"]) for m, L in T.items()}
rec["gates"] = dict(dch=dict(now=rec["class_nmi_primary"]["DCH"], expected=(0.8173 if ds == "imnet" else 0.768)),
                    f2_plain=dict(now=rec["class_nmi_primary"]["F2 Centroid-Softmax+DCH (plain)"], expected=(0.794 if ds == "imnet" else 0.769)),
                    f2_mc=dict(now=rec["class_nmi_primary"]["F2 Centroid-Softmax+DCH (mc)"], expected=(0.818 if ds == "imnet" else 0.752)))
boot = {m: joint_class_bootstrap(T["DCH"], T[m], refs, K, pkeys, B=1000, seed=0) for m in ("M1 Mean-Prob", "M2 Cache+L2H (P)", "M3 Cache+L2H (log P)", "F2 Centroid-Softmax+DCH (plain)", "F2 Centroid-Softmax+DCH (mc)")}
hb = holm_bonferroni({m: boot[m]["p_raw"] for m in ("M1 Mean-Prob", "M2 Cache+L2H (P)", "F2 Centroid-Softmax+DCH (mc)")})
for m in boot:
    boot[m]["p_holm3"] = hb.get(m)
rec["bootstrap_dch_minus"] = boot
act = st[f"n_fused_{used}"] > 0
tt = {m: T[m] for m in ("DCH", "M1 Mean-Prob", "M2 Cache+L2H (P)", "F2 Centroid-Softmax+DCH (mc)")}
for sd in range(10):
    tt[f"Random_s{sd}"] = random_tree_labels(K, sd)
rec["tree_metrics"] = {m: v for m, v in tree_metrics(tt, refs, pkeys, act).items() if not m.startswith("Random")}
rec["seconds"]["total"] = time.time() - t0; rec["frozen_check_end"] = frozen_check()
json.dump(rec, open(f"{OUT}/{ds}.json", "w"), indent=1, default=float); print("DONE", ds, json.dumps(rec["class_nmi_primary"]), rec["gates"], json.dumps(rec["F5"]), flush=True)
