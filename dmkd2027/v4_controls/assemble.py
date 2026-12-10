"""Collect the stage outputs into the five deliverable JSON files (raw floats, never rounded).
Usage: python assemble.py
"""
import json, glob
import numpy as np
from common import *


def J(p):
    return json.load(open(p))


def agg(vals):
    a = np.asarray(vals, dtype=np.float64)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else None, values=a.tolist())


hw = hardware()
# The flags hardware() reads belong to this CPU-only assembly process; record what each computing job actually used.
for _k in ("allow_tf32", "allow_fp16_reduced_precision_reduction"):
    hw.pop(_k, None)
hw["precision"] = dict(
    gpu_stream_and_r3=("gpu_stream.py (gap calibration, ImageNet-1K and iNaturalist21 LOO streams, 5-fold OOF, 50k validation) and "
                       "r3.py (R3a, R3b) call set_precision(): cuda.matmul.allow_tf32=False, cudnn.allow_tf32=False, "
                       "allow_fp16_reduced_precision_reduction=False, allow_bf16_reduced_precision_reduction=False "
                       "(work/r3a.json and work/r3b.json record False/False)"),
    r5_trees14_build=("GPU cache probabilities through frozen dch_v3 (core.py sets allow_tf32=False); the fp16/bf16 "
                      "reduced-precision-reduction flags stayed at the PyTorch default, which affects half-precision GEMMs only; "
                      "every tensor in this job is float32"),
    cpu_only="r2_l2h.py, r_imnet.py, timing_cpu.py, r5_trees14.py metrics and assemble.py",
    accumulation="cosine blocks in fp32, converted to float64 before the online max-shifted exp-sum; Q, n, pi accumulated in float64")
fc = frozen_check()

# ---------------------------------------------------------------- R1 (written by r_imnet.py; add the compact required-field table)
r1 = J(f"{RES}/r1_imagenet_external_baselines.json")
r1["table"] = {}
for m, v in r1["methods"].items():
    e = v["eval"]
    row = dict(cls6=e["cls6"], cls5=e["cls5"], AO=e["AO"], per_ref=e["per_ref"], smp5=e["smp5"], dp6=e["dp6"], k2_max=e["k2_max"])
    for b in ("boot5", "boot6"):
        if b in v:
            row[b] = dict(diff=v[b]["diff"], ci_bca=v[b]["ci_bca"], p_raw=v[b]["p_raw"])
    r1["table"][m] = row
r1["hardware"] = hw; r1["frozen_check"] = fc
r1["bootstrap"] = "paired joint class-level bootstrap over all 1000 leaves, B=1000, seed 0, BCa interval; diff = DCH - baseline"
dump(r1, f"{RES}/r1_imagenet_external_baselines.json")

# ---------------------------------------------------------------- R2
raw = J(f"{RES}/r2_raw.json"); recs = raw["records"]


def pick(r):
    e = r["eval"]
    return dict(cls6=e["cls6"], cls5=e["cls5"], AO=e["AO"], per_ref=e["per_ref"], dp6=e["dp6"], k2_max=e["k2_max"], k2_sizes=e["k2_sizes"],
                smp5=e["smp5"], active=r["active"], seconds=r["seconds"], tau=r.get("tau"), ipf_iters=r.get("ipf_iters"), n_queries=r["n_queries"])


E2 = J(f"{W}/v3_runs/results/exp2_subsampling_probe.json")["softened_probe"]
settings = {}
checks = {}
for meth, label in (("L2H", "Softened Linear Probe + L2H"), ("DCH", "Softened Linear Probe + DCH")):
    for tn in ("tau_1", "gap_k4", "tau_5"):
        v = pick(recs[f"val|{tn}|{meth}"])
        oo = [pick(recs[f"oof_s{s}|{tn}|{meth}"]) for s in range(5)]
        a = {k: agg([o[k] for o in oo]) for k in ("cls6", "cls5", "AO", "dp6", "k2_max", "active", "seconds", "tau", "smp5")}
        a["per_ref"] = {r: agg([o["per_ref"][r] for o in oo]) for r in oo[0]["per_ref"]}
        settings[f"{label}|{tn}"] = dict(val50k=v, oof50k_5seed=a)
        if meth == "DCH":
            checks[f"val|{tn}"] = dict(this_run_cls5=v["cls5"], exp2_mean5=E2["imagenet_val50k"]["curve"][tn]["score"]["mean5"])
            checks[f"oof|{tn}"] = dict(this_run_cls5=[o["cls5"] for o in oo], exp2_mean5=[E2["imagenet_oof50k_seeds"][s]["curve"][tn]["score"]["mean5"] for s in range(5)])
cache = {k.split("|")[1]: pick(v) for k, v in recs.items() if k.startswith("cacheval|")}
r2 = dict(spec=raw["spec"], delta_z=raw["delta_z"], tau_gap=raw["tau_gap"], tau_fixed=raw["tau_fixed"], seed_rule=raw["seed_rule"],
          settings=settings, cache_plus_l2h_val50k=cache, cache_plus_l2h_definitions={
              "CacheL2H_P_as_logits": "L2H (small_main.l2h_steps) with the kappa=4 cache probabilities P used as the logits",
              "CacheL2H_logP": "L2H with log(P + 1e-12) as the logits (its softmax returns P)",
              "LegacyCacheL2H_P": "small_main.cache_l2h(P, log=False): the earlier Cache-L2H baseline (mean confidence per source group, masked renormalized P)",
              "LegacyCacheL2H_logP": "small_main.cache_l2h(P, log=True)"},
          reference_full_oof_L2H_tau1=pick(recs["oof_full|tau_1|L2H"]),
          check_dch_vs_exp2=checks, hardware=hw, wall_seconds=raw["wall_seconds"], note=raw["note"],
          active_definition="L2H: number of classes that are the argmax of at least one query; DCH: |A| (active sources)")
dump(r2, f"{RES}/r2_softened_l2h_controls.json")

# ---------------------------------------------------------------- R3
a = J(f"{WORK}/r3a.json"); b = J(f"{WORK}/r3b.json")
ex = lambda n: J(f"{W}/v3_runs/results/exp1/{n}.json")
refs = dict(cifar100_DCH_kappa4=ex("cifar100")["kappa_curve"]["4.0"]["score"]["primary"],
            imagenet_DCH=r1["table"]["DCH"],
            inat21_DCH_mean_kernel=b["results"]["inat21|mean|predicted_top1"]["eval"]["primary"],
            scannet200_DCH=b["scannet200_reference_dch"])
r3 = dict(spec="R3 algorithmic controls", r3a=dict(definition=J(f"{WORK}/r3a.json").get("spec"), results=a["results"], checks=a["checks"], seconds=a["seconds"]),
          r3b=dict(definition=b["spec"], imagenet=b["imagenet"], results=b["results"], scannet200_reference=b["scannet200_reference_dch"],
                   inat_reproducibility=b["inat_reproducibility"]),
          references=refs, hardware=hw, frozen_check=fc)
dump(r3, f"{RES}/r3_algorithmic_controls.json")

# ---------------------------------------------------------------- R5
def shard_timings(d):
    ts = [J(p) for p in sorted(glob.glob(f"{WORK}/{d}/timing_*.json"))]
    keys = [k for k in ("t_load_features_s", "t_stream_P_s", "t_suffstats_standard_s", "t_extras_s", "t_total_s", "peak_vram_allocated_gib", "peak_vram_reserved_gib", "peak_host_rss_gib") if k in ts[0]]
    return dict(n_shards=len(ts), per_shard=ts, max={k: max(t[k] for t in ts) for k in keys}, sum={k: sum(t[k] for t in ts) for k in keys})


r5p = J(f"{WORK}/r5_imagenet_part.json")
tc = J(f"{WORK}/timing_cpu.json")
r5 = dict(
    hardware=hw, frozen_check=fc,
    timing=dict(
        imagenet1k=dict(N=1281167, K=1000, gap_calibration=J(f"{WORK}/imnet_deltas_timing.json"), loo_stream_clean=shard_timings("imnet_loo_clean"),
                        post_cache_cpu=tc["runs"]["imagenet1k"], validation_cache_50k=J(f"{WORK}/imnet_val_P_k4.json"),
                        five_fold_oof_cache=dict(deltas=J(f"{WORK}/imnet_oof_deltas.json"), stream=shard_timings("imnet_oof"))),
        inat21=dict(N=2686843, K=1103, gap_calibration=J(f"{WORK}/inat_deltas_timing.json"), loo_stream_clean=shard_timings("inat_loo_clean"),
                    post_cache_cpu=tc["runs"]["inat21"]),
        cpu_timing_conditions=dict(loadavg_at_start=tc["loadavg_at_start"], loadavg_at_end=tc["loadavg_at_end"], omp_num_threads=tc["omp_num_threads"]),
        notes=["(a) gap calibration: compute_delta_s on one GPU for both encoders, 20000 calibration queries against the full LOO bank, feature load included",
               "(b) LOO streaming: shards run in parallel, one per GPU (ImageNet 8, iNat 6, the v3 sharding); wall clock = max over shards; iNat computes the sum and class-mean kernels in the same pass",
               "(c) post-cache: frozen tree_from_stats on CPU, three runs; (d) centroid: all_centroid_trees (class means streamed from disk and all 10 trees), three runs",
               "clean passes ran alone on the GPUs; the CPU timings ran after all other jobs"]),
    controlled_sample_nmi=r5p["controlled_sample_nmi"],
    tree_metrics_14=J(f"{WORK}/r5_trees14.json"),
    concurrent_load_timings_from_r_imnet=dict(note="measured while other jobs ran; superseded by timing.post_cache_cpu", values=r5p["timing_cpu"]),
)
dump(r5, f"{RES}/r5_runtime_and_tree_metrics.json")
print("ASSEMBLED", flush=True)
