"""R2: Softened Linear Probe + L2H vs Softened Linear Probe + DCH on matched ImageNet-1K queries, and Cache + L2H.

Inputs (unchanged artifacts): phaseD/work/e4_imagenet_{val,oof}.npy (RULES_05 E4 probe: AdamW, 30 epochs, batch 4096,
lr 1e-3, weight decay chosen per fold from {0, 1e-4, 1e-3}; val logits = mean of the five fold models), the 50k OOF
query draws of exp2 (rng 5000+seed, 50 per class), and the kappa=4 validation cache P from gpu_stream.py val.
L2H = phaseA2/small_main.l2h_steps (the implementation behind the Table 1A "Linear Probe + L2H" row), unchanged.
Usage: python r2_l2h.py NPROC
"""
import sys, os, json, time
import numpy as np
from common import *
from multiprocessing import Pool

TAU_FIXED = 5.0


def probe_P(z, tau):
    z = np.asarray(z, dtype=np.float64) / tau
    z = z - z.max(axis=1, keepdims=True)
    P = np.exp(z)
    P /= P.sum(axis=1, keepdims=True)
    return P


def job(spec):
    import small_main as SM
    from dch_v3.core import run_dch_from_P
    _, yv = imnet_labels()
    name, kind, src, tau = spec["name"], spec["kind"], spec["src"], spec["tau"]
    if src == "val":
        Z = np.load(f"{PD}/work/e4_imagenet_val.npy").astype(np.float64)
    elif src.startswith("oof_s"):
        Z = np.load(f"{WORK}/r2_oof50k_{src}.npy").astype(np.float64)
    elif src == "oof_full":
        Z = np.load(f"{PD}/work/e4_imagenet_oof.npy").astype(np.float64)
    elif src == "cacheval":
        Z = np.load(f"{WORK}/imnet_val_P_k4.npy").astype(np.float64)
    probe_leaf = np.load(f"{PD}/work/e4_imagenet_val.npy").argmax(1)
    cache_leaf = np.load(f"{WORK}/imnet_val_P_k4.npy").argmax(1)
    rec = dict(name=name, kind=kind, src=src, n_queries=int(len(Z)))
    t = time.time()
    if kind == "L2H":
        logits = Z / tau
        st = SM.l2h_steps(logits)
        L = SM.steps_labels(st, 1000)
        rec.update(tau=tau, active=int(len(np.unique(logits.argmax(1)))))
        leaf = probe_leaf
    elif kind == "DCH":
        P = probe_P(Z, tau).astype(np.float32)
        L, info = run_dch_from_P(P, 1000)
        rec.update(tau=tau, active=int(info["tree"]["A"]), ipf_iters=info["ipf"].get("iters"), ipf_converged=info["ipf"].get("converged"))
        leaf = probe_leaf
    elif kind == "CacheL2H_P_as_logits":
        st = SM.l2h_steps(Z.copy()); L = SM.steps_labels(st, 1000); rec.update(active=int(len(np.unique(Z.argmax(1))))); leaf = cache_leaf
    elif kind == "CacheL2H_logP":
        lg = np.log(Z + 1e-12); st = SM.l2h_steps(lg); L = SM.steps_labels(st, 1000); rec.update(active=int(len(np.unique(Z.argmax(1))))); leaf = cache_leaf
    elif kind == "LegacyCacheL2H_P":
        L = SM.cache_l2h(Z, False); rec.update(active=int(len(np.unique(Z.argmax(1))))); leaf = cache_leaf
    elif kind == "LegacyCacheL2H_logP":
        L = SM.cache_l2h(Z, True); rec.update(active=int(len(np.unique(Z.argmax(1))))); leaf = cache_leaf
    rec["seconds"] = time.time() - t
    rec["eval"] = imnet_eval(L, leaf, yv)
    rec["leaf_predictor"] = "probe val top-1 (mean of 5 fold models)" if leaf is probe_leaf else "kappa=4 cache val top-1"
    if spec.get("save"):
        np.savez(f"{WORK}/{spec['save']}", **{str(k): v for k, v in L.items()})
    return rec


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    t0 = time.time()
    yt, yv = imnet_labels()
    K = 1000
    # 50k OOF draws exactly as exp2_subsampling_and_probe.py section 3c
    cls_idx = [np.flatnonzero(yt == c) for c in range(K)]
    Zio = np.load(f"{PD}/work/e4_imagenet_oof.npy", mmap_mode="r")
    dz = {}
    for seed in range(5):
        rng = np.random.default_rng(5000 + seed)
        q_idx = np.sort(np.concatenate([rng.choice(cls_idx[c], size=50, replace=False) for c in range(K)]))
        Zs = np.array(Zio[q_idx], dtype=np.float64, copy=True)
        np.save(f"{WORK}/r2_oof50k_oof_s{seed}.npy", Zs)
        dz[f"oof_s{seed}"] = float(np.median(Zs.max(1) - Zs.mean(1)))
    Ziv = np.load(f"{PD}/work/e4_imagenet_val.npy").astype(np.float64)
    dz["val"] = float(np.median(Ziv.max(1) - Ziv.mean(1)))
    specs = []
    for src in ["val"] + [f"oof_s{s}" for s in range(5)]:
        for tn, tau in (("tau_1", 1.0), ("gap_k4", dz[src] / KAPPA), ("tau_5", TAU_FIXED)):
            specs.append(dict(name=f"{src}|{tn}|L2H", kind="L2H", src=src, tau=tau))
            specs.append(dict(name=f"{src}|{tn}|DCH", kind="DCH", src=src, tau=tau))
    for kind in ("CacheL2H_P_as_logits", "CacheL2H_logP", "LegacyCacheL2H_P", "LegacyCacheL2H_logP"):
        specs.append(dict(name=f"cacheval|{kind}", kind=kind, src="cacheval", tau=None))
    specs.append(dict(name="oof_full|tau_1|L2H", kind="L2H", src="oof_full", tau=1.0, save="l2h_probe_oof_full_tau1_labels.npz"))
    specs.sort(key=lambda s: s["src"] != "oof_full")  # start the 1.28M job first
    with Pool(nproc) as pool:
        recs = pool.map(job, specs, chunksize=1)
    out = dict(spec="R2 softened linear probe + L2H vs + DCH, and cache + L2H (ImageNet-1K)", delta_z=dz,
               tau_gap={k: v / KAPPA for k, v in dz.items()}, tau_fixed=TAU_FIXED, seed_rule="OOF 50k draws: numpy default_rng(5000+seed), 50 per class, seeds 0-4 (exp2)",
               records={r["name"]: r for r in recs}, hardware=hardware(), wall_seconds=time.time() - t0,
               note="L2H runtime is single-process CPU wall time; DCH on probe P is CPU (run_dch_from_P).")
    dump(out, f"{RES}/r2_raw.json")
    print("R2_DONE", time.time() - t0, flush=True)
