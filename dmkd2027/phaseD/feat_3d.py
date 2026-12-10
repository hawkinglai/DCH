"""RULES_05 A8 (ScanNet200 objects) and A9 (ScanObjectNN) with the frozen t-FCW standalone extractor. Coarse labels are never read here.
Usage: feat_3d.py map | scannet GPU | sonn GPU"""
import sys, os, json, glob, time, numpy as np; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); O = H + "/feat"; D = os.environ["DCH_DATA"] + "/datasets"; SP = D + "/ScanNet_v2_pointcept"; RAW = D + "/ScanNet_v2/scans"; which = sys.argv[1]
def scenes(sp): return sorted(glob.glob(f"{SP}/{sp}/scene*"))
if which == "map":   # segment200 index -> ScanNet category (tsv `category` of the raw label), from train scenes (vertex-level agreement)
    from collections import Counter; import csv; C = {}
    TSV = {r["raw_category"]: r["category"] for r in csv.DictReader(open(D + "/ScanNet_v2/scannetv2-labels.combined.tsv"), delimiter="\t")}
    for d in scenes("train"):
        s = os.path.basename(d); seg = np.load(d + "/segment200.npy").ravel(); si = np.array(json.load(open(f"{RAW}/{s}/{s}_vh_clean_2.0.010000.segs.json"))["segIndices"]); assert len(si) == len(seg)
        lab = {}; [lab.update({x: TSV.get(g["label"], "?" + g["label"]) for x in g["segments"]}) for g in json.load(open(f"{RAW}/{s}/{s}.aggregation.json"))["segGroups"]]; raw = np.array([lab.get(x, "") for x in si], dtype=object)
        for k in np.unique(seg[seg >= 0]): C.setdefault(int(k), Counter()).update(raw[seg == k].tolist())
    M = {}; bad = []
    for k, c in sorted(C.items()):
        (top, n), tot = c.most_common(1)[0], sum(c.values()); M[k] = dict(category=top, share=n / tot, vertices=tot, other=c.most_common(3)[1:])
        if top == "" or top.startswith("?") or n / tot < 0.99: bad.append((k, c.most_common(3)))
    raws = [v["category"] for v in M.values()]; print("indices", len(M), "max index", max(M), "distinct raw", len(set(raws)), "share<0.99 or unlabeled:", bad[:10])
    assert not bad and len(set(raws)) == len(raws), "segment200 -> category is not one-to-one"
    json.dump(M, open(O + "/scannet200_index_map.json", "w"), indent=1); print("MAP_OK"); sys.exit()
import torch; sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseB/tfcw_standalone"); from tfcw import features; from pointnet2_ops import pointnet2_utils
dev = f"cuda:{sys.argv[2]}"; t0 = time.time()
def feats(X):
    return np.concatenate([features(torch.from_numpy(X[i:i + 64]).to(dev)).float().cpu().numpy() for i in range(0, len(X), 64)])
if which == "scannet":
    M = json.load(open(O + "/scannet200_index_map.json")); EXC = {int(k) for k, v in M.items() if v["category"] in ("wall", "floor", "ceiling")}; assert len(EXC) == 3, EXC; rng = np.random.default_rng(3407); os.makedirs(O + "/scannet200", exist_ok=True)
    for sp in ("train", "val"):
        P, meta, drop = [], [], dict(ignore=0, excluded=0, small=0)
        for d in scenes(sp):
            xyz = np.load(d + "/coord.npy").astype(np.float64); ins = np.load(d + "/instance.npy").ravel(); seg = np.load(d + "/segment200.npy").ravel()
            for k in np.unique(ins[ins >= 0]):
                m = ins == k; v, c = np.unique(seg[m], return_counts=True); cls = int(v[np.argmax(c)])   # ties -> smallest index (np.unique sorted, argmax first)
                if cls < 0: drop["ignore"] += 1; continue
                if cls in EXC: drop["excluded"] += 1; continue
                p = xyz[m]; n = len(p)
                if n < 256: drop["small"] += 1; continue
                p = p - p.mean(0); p = p / np.linalg.norm(p, axis=1).max()
                if n < 1024: r = -(-1024 // n); p = np.concatenate([p] + [p + rng.normal(0, 1e-5, p.shape) for _ in range(r - 1)])
                t = torch.from_numpy(p.astype(np.float32))[None].to(dev).contiguous(); j = pointnet2_utils.furthest_point_sample(t, 1024).long()[0]; P.append(t[0, j].cpu().numpy()); meta.append((os.path.basename(d), int(k), n, cls))
        X = np.stack(P); F = feats(X); assert np.isfinite(F).all(); np.save(f"{O}/scannet200/{sp}.npy", F.astype(np.float32)); np.save(f"{O}/scannet200/{sp}_y.npy", np.array([m[3] for m in meta])); json.dump(dict(meta=meta, dropped=drop), open(f"{O}/scannet200/{sp}_meta.json", "w"))
        print("scannet", sp, F.shape, drop, f"{time.time() - t0:.0f}s", flush=True)
if which == "sonn":
    import h5py; os.makedirs(O + "/scanobjectnn", exist_ok=True)
    for var, sub in (("obj_bg", "main_split"), ("obj_only", "main_split_nobg")):
        for sp, f in (("train", "training_objectdataset.h5"), ("test", "test_objectdataset.h5")):
            with h5py.File(f"{D}/ScanObjectNN_h5/{sub}/{f}", "r") as h: X = h["data"][:, :1024].astype(np.float32); y = h["label"][:].astype(np.int64).ravel()
            F = feats(X); assert np.isfinite(F).all(); np.save(f"{O}/scanobjectnn/{var}_{sp}.npy", F); np.save(f"{O}/scanobjectnn/{var}_{sp}_y.npy", y); print("sonn", var, sp, F.shape, len(np.unique(y)), f"{time.time() - t0:.0f}s", flush=True)
print("DONE", which)
