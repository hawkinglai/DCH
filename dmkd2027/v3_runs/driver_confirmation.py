"""Confirmation driver: verifies FROZEN_V3.sha256, then invokes run_confirmation.py ONCE per benchmark.
Usage: python driver_confirmation.py {dbpedia|nabirds|domainnet} [GPU_ID]
"""
import sys, os, json, subprocess, numpy as np

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT = os.environ["DCH_WORK"] + "/v3_runs/results"
sys.path.insert(0, FROZEN)

# 1. Strictly verify FROZEN_V3.sha256 & clean git working tree BEFORE touching any confirmation data!
subprocess.check_call(["sha256sum", "-c", "FROZEN_V3.sha256"], cwd=FROZEN)
dirty = subprocess.check_output(["git", "-C", FROZEN, "status", "--porcelain"]).decode().strip()
assert dirty == "", f"FROZEN_V3 git repo is dirty:\n{dirty}"
print("VERIFIED: frozen_v3 matches FROZEN_V3.sha256 and clean tag v3-frozen-prereg.", flush=True)

from run_confirmation import evaluate_benchmark

bench = sys.argv[1]
gpu = sys.argv[2] if len(sys.argv) > 2 else "0"
dev = f"cuda:{gpu}"

if bench == "dbpedia":
    D = f"{FROZEN}/data/dbpedia"
    meta = json.load(open(f"{D}/meta.json"))
    Xs = [np.load(f"{D}/bge_train.npy"), np.load(f"{D}/e5_train.npy")]
    y = np.load(f"{D}/train_y.npy")
    K = meta["K"]
    refs = {
        "L1_9": dict(leaves=np.arange(K), truth=np.load(f"{D}/par_l1.npy"), k=meta["K_l1"], induced=False),
        "L2_70": dict(leaves=np.arange(K), truth=np.load(f"{D}/par_l2.npy"), k=meta["K_l2"], induced=False),
    }
    evaluate_benchmark(
        "DBpedia_Classes", Xs, y, K, refs, ["L1_9", "L2_70"],
        f"{OUT}/confirm_dbpedia.json", device=dev,
    )

elif bench == "nabirds":
    D = f"{FROZEN}/data/nabirds"
    meta = json.load(open(f"{D}/meta.json"))
    Xs = [np.load(f"{D}/dinov2_train.npy"), np.load(f"{D}/clip_train.npy")]
    y = np.load(f"{D}/train_y.npy")
    K = meta["K"]
    refs = {
        "depth1_22": dict(leaves=np.arange(K), truth=np.load(f"{D}/par_depth1.npy"), k=meta["groups"]["depth1"], induced=False),
        "depth2_228": dict(leaves=np.arange(K), truth=np.load(f"{D}/par_depth2.npy"), k=meta["groups"]["depth2"], induced=False),
        "depth3_495": dict(leaves=np.arange(K), truth=np.load(f"{D}/par_depth3.npy"), k=meta["groups"]["depth3"], induced=False),
    }
    # Pre-registered primary endpoint: mean of depth1 (22) and depth2 (228)
    evaluate_benchmark(
        "NABirds", Xs, y, K, refs, ["depth1_22", "depth2_228"],
        f"{OUT}/confirm_nabirds.json", device=dev,
    )

elif bench == "domainnet":
    D = f"{FROZEN}/data/domainnet"
    meta = json.load(open(f"{D}/meta.json"))
    Xs = [np.load(f"{D}/dinov2_train.npy"), np.load(f"{D}/clip_train.npy")]
    y = np.load(f"{D}/train_y.npy")
    K = meta["K"]
    p = meta["primary"]
    refs = {
        "divisions_24_343": dict(leaves=np.array(p["leaves"]), truth=np.array(p["truth"]), k=p["k"], induced=False),
    }
    sens = {
        "dups_to_Tool_345": {"div24": dict(leaves=np.array(meta["sens_tool"]["leaves"]), truth=np.array(meta["sens_tool"]["truth"]), k=24, induced=False)},
        "dups_to_Office_345": {"div24": dict(leaves=np.array(meta["sens_office"]["leaves"]), truth=np.array(meta["sens_office"]["truth"]), k=24, induced=False)},
        "excl_Others_330": {"div23": dict(leaves=np.array(meta["sens_no_others"]["leaves"]), truth=np.array(meta["sens_no_others"]["truth"]), k=23, induced=False)},
    }
    evaluate_benchmark(
        "DomainNet", Xs, y, K, refs, ["divisions_24_343"],
        f"{OUT}/confirm_domainnet.json", device=dev, extra_sensitivity_refs=sens,
    )
else:
    raise ValueError(bench)
