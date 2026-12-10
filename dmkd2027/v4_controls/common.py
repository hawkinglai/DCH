"""v4 controls (server_rerun_spec_for_claude.md): shared paths, precision flags, hardware metadata, evaluation helpers.

The frozen v3 module (frozen_v3/dch_v3, FROZEN_V3.sha256) is imported unchanged. Nothing here alters a DCH constant:
kappa=4, empty-source threshold 0.05, IPF tol 1e-10, max 200 iterations, QI-micro + row-L2 + active UPGMA + host inheritance.
"""
import os, sys, json, time, platform, resource, subprocess
import numpy as np

W = os.environ["DCH_WORK"]
FROZEN = f"{W}/frozen_v3"
A2 = f"{W}/phaseA2"
PD = f"{W}/phaseD"
V4 = f"{W}/v4_controls"
WORK = f"{V4}/work"
RES = f"{V4}/results"
D = os.environ["DCH_DATA"]
W2 = f"{W}/smoke_02b/work"
TMP_IMNET = f"{W}/v3_runs/results/exp1/_tmp_imnet"
TMP_INAT = f"{W}/v3_runs/results/exp1/_tmp_inat"
for p in (f"{W}/phaseB", PD, A2, FROZEN):
    if p not in sys.path:
        sys.path.insert(0, p)
os.makedirs(WORK, exist_ok=True)
os.makedirs(RES, exist_ok=True)

KAPPA = 4.0
SEED = 0


def set_precision():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def frozen_check():
    out = subprocess.run(["sha256sum", "-c", "FROZEN_V3.sha256"], cwd=FROZEN, capture_output=True, text=True)
    return dict(ok=(out.returncode == 0), report=out.stdout.strip())


def hardware():
    import torch
    cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")]
    mem_kb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1])
    ng = torch.cuda.device_count()
    return dict(
        hostname=platform.node(), cpu_model=cpu[0] if cpu else "?", cpu_logical_cores=len(cpu),
        host_ram_gib=mem_kb / 1048576.0, gpu_count=ng,
        gpu_names=[torch.cuda.get_device_name(i) for i in range(ng)],
        gpu_total_mem_gib=[torch.cuda.get_device_properties(i).total_memory / 2**30 for i in range(ng)],
        torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__, python=platform.python_version(),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        allow_fp16_reduced_precision_reduction=bool(torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
        note="nvidia-smi unavailable on this host during the run (NVML driver/library version mismatch); devices queried through torch",
    )


def peak_host_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0


def dump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


# ---------------------------------------------------------------- ImageNet-1K
def imnet_labels():
    z = np.load(f"{A2}/work/imnet_labels.npz")
    return z["yt"].astype(np.int64), z["yv"].astype(np.int64)


def imnet_refs():
    import imeval as I
    refs = {r: dict(leaves=I.REFS[r][0], truth=I.REFS[r][1], k=k, induced=(r != "artifact_organism")) for r, k in I.KREF.items()}
    k6 = list(I.KREF.keys())
    k5 = [r for r in k6 if r != "artifact_organism"]
    return refs, k6, k5


def imnet_eval(L, leaf, yv, act=None):
    """Same call as the v3 Table 1 cells (fast8gpu_imnet_full.py assemble, step 7): imeval.evaluate with act = all ones
    unless an active mask is passed. Returns Class-NMI (6/5/AO/per reference), Sample-NMI with the given flat predictor,
    DP over active leaves, and the K=2 larger-cluster size."""
    import imeval as I
    K = 1000
    _, k6, k5 = imnet_refs()
    a = np.ones(K, dtype=bool) if act is None else np.asarray(act, dtype=bool)
    e = I.evaluate(L, a, np.asarray(leaf, dtype=np.int64), yv, dp=True)
    lab2 = L[2]
    sizes = np.bincount(np.unique(lab2, return_inverse=True)[1])
    return dict(
        cls6=float(np.mean([e[r]["cls"] for r in k6])), cls5=float(np.mean([e[r]["cls"] for r in k5])),
        AO=float(e["artifact_organism"]["cls"]),
        per_ref={r: float(e[r]["cls"]) for r in k6},
        smp6=float(np.mean([e[r]["smp"] for r in k6])), smp5=float(np.mean([e[r]["smp"] for r in k5])),
        per_ref_smp={r: float(e[r]["smp"]) for r in k6},
        dp6=float(np.mean([e[r]["dpA"] for r in k6])), dp5=float(np.mean([e[r]["dpA"] for r in k5])),
        per_ref_dp={r: float(e[r]["dpA"]) for r in k6},
        k2_max=int(sizes.max()), k2_sizes=sorted(sizes.tolist(), reverse=True),
        dp_leaf_set="all K leaves" if act is None else f"{int(a.sum())} active leaves",
    )


def imnet_eval_cls(L):
    """Class-level metrics only (no predictor needed): uses the dch_v3 eval_refs path (same as the bootstrap)."""
    from dch_v3 import eval_refs
    refs, k6, k5 = imnet_refs()
    e6 = eval_refs(L, refs, k6)
    return dict(cls6=e6["primary"], cls5=float(np.mean([e6["per_ref"][r] for r in k5])),
                AO=e6["per_ref"]["artifact_organism"], per_ref=e6["per_ref"])


def labels_from_Z(Z, K):
    from scipy.cluster.hierarchy import fcluster
    return {k: fcluster(Z, t=k, criterion="maxclust") - 1 for k in range(K, 1, -1)}


def boot_vs(L_main, L_base, which):
    """Paired joint class-level BCa bootstrap (B=1000, seed 0) on the 5- or 6-reference ImageNet mean."""
    from dch_v3 import joint_class_bootstrap
    refs, k6, k5 = imnet_refs()
    keys = k5 if which == 5 else k6
    b = joint_class_bootstrap(L_main, L_base, refs, 1000, keys, B=1000, seed=0)
    return dict(diff=b["diff"], ci_bca=b["ci_bca"], ci_pct=b["ci_pct"], p_raw=b["p_raw"], main=b["main"], base=b["base"],
                B=b["B"], seed=b["seed"])
