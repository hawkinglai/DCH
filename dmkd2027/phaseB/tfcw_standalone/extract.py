import sys, os, glob, time, json, hashlib, numpy as np, torch, h5py; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from tfcw import features; from pointnet2_ops import pointnet2_utils
OUT = H + "/feat"; os.makedirs(OUT, exist_ok=True); MN = os.environ["DCH_DATA"] + "/datasets/modelnet40_ply_hdf5_2048"; SN = os.path.expanduser("~/pointmae_tfcw_gate_v1/Point-MAE/data/ShapeNet55-34"); dev = "cuda:0"
def run(batches): return np.concatenate([features(b.to(dev)).float().cpu().numpy() for b in batches])
def mn(split):
    fs = sorted(glob.glob(f"{MN}/ply_data_{split}*.h5")); X, y = [], []
    for f in fs:
        with h5py.File(f, "r") as h: X.append(h["data"][:, :1024].astype(np.float32)); y.append(h["label"][:].astype(np.int64).ravel())
    X, y = np.concatenate(X), np.concatenate(y); return run(torch.from_numpy(X[i:i + 64]) for i in range(0, len(X), 64)), y
def sn(split):
    L = open(f"{SN}/ShapeNet-55/{split}.txt").read().split(); ids = sorted({x.split("-")[0] for s in ("train", "test") for x in open(f"{SN}/ShapeNet-55/{s}.txt").read().split()}); y = np.array([ids.index(x.split("-")[0]) for x in L])
    from concurrent.futures import ThreadPoolExecutor
    def ld(n): a = np.load(f"{SN}/shapenet_pc/{n}").astype(np.float32); a -= a.mean(0); return a / np.linalg.norm(a, axis=1).max()
    def gen():
        with ThreadPoolExecutor(24) as ex:
            for i in range(0, len(L), 64):
                b = torch.from_numpy(np.stack(list(ex.map(ld, L[i:i + 64])))).to(dev); j = pointnet2_utils.furthest_point_sample(b.contiguous(), 1024).long(); yield b[torch.arange(len(b), device=dev)[:, None], j]
    return run(gen()), y
for ds, fn, sp in (("modelnet40", mn, ("train", "test")), ("shapenet55", sn, ("train", "test"))):
    for s in sp: t = time.time(); f, y = fn(s); assert np.isfinite(f).all(); np.save(f"{OUT}/{ds}_{s}.npy", f); np.save(f"{OUT}/{ds}_{s}_y.npy", y); print(ds, s, f.shape, f"classes {len(np.unique(y))} {time.time() - t:.0f}s sha", hashlib.sha256(f.tobytes()).hexdigest()[:16], flush=True)
