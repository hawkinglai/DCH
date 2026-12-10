"""F9: Places365 DINOv2 at the 224 recipe. Re-extract the 36,500 images (same parquet order as probe3_places365.py extract)
with Resize(256,bicubic)->CenterCrop(224), fp32, TF32 off, L2-normalised; then the frozen DCH and the 10 centroids with the
518 features swapped for the 224 ones (CLIP unchanged). The frozen tables keep the 518 numbers; this is a recipe control.
Usage: python f9_places224.py extract GPU | python f9_places224.py run GPU
"""
import sys, os, io, glob, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np, torch
from common import *
OUT = f"{W}/final_round/F9"; os.makedirs(OUT, exist_ok=True); ROOT = f"{W}/probes_20261206/places365"
cmd, gpu = sys.argv[1], int(sys.argv[2]); dev = f"cuda:{gpu}"
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
if cmd == "extract":
    import pyarrow.parquet as pq
    from PIL import Image
    from torchvision import transforms
    m = torch.hub.load(D + "/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False)
    mi, _ = m.load_state_dict(torch.load(D + "/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu"), strict=False); assert not mi
    m = m.float().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    feats, ys = [], []
    with torch.no_grad():
        for pf in sorted(glob.glob(f"{ROOT}/pq/val_*.parquet")):
            tbl = pq.read_table(pf); imgs = tbl["image"].to_pylist(); ys.extend(tbl["label"].to_pylist())
            for s in range(0, len(imgs), 64):
                x = torch.stack([tf(Image.open(io.BytesIO(it["bytes"] if isinstance(it, dict) else it)).convert("RGB")) for it in imgs[s:s + 64]]).to(dev)
                feats.append(torch.nn.functional.normalize(m(x).float(), dim=1).cpu().numpy())
    F = np.concatenate(feats).astype(np.float32); y = np.array(ys, np.int64)
    assert np.array_equal(y, np.load(f"{ROOT}/val_y.npy")) and F.shape[0] == 36500
    np.save(f"{OUT}/dinov2_val_224.npy", F); print("EXTRACT DONE", F.shape, flush=True)
else:
    from f12_sets import load
    from dch_v3 import run_dch_v3, all_centroid_trees, eval_refs
    set_precision()
    Xs, y, K, refs, pkeys = load("places365"); X224 = np.load(f"{OUT}/dinov2_val_224.npy")
    a = Xs[0] / np.linalg.norm(Xs[0], axis=1, keepdims=True); cos518_224 = (a * X224).sum(1)
    res = dict(spec=__doc__, cos_518_vs_224=dict(median=float(np.median(cos518_224)), min=float(cos518_224.min())), runs={})
    for tag, XX in (("518", Xs), ("224", [X224, Xs[1]])):
        ct, cr = all_centroid_trees(XX, y, K); L, P, info = run_dch_v3(XX, XX, y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=cr["bb_plain"])
        sc = {"DCH": float(eval_refs(L, refs, pkeys)["primary"])}; sc.update({m: float(eval_refs(ct[m], refs, pkeys)["primary"]) for m in ct})
        res["runs"][tag] = dict(kernel=info["kernel_used"], deltas=info["deltas"], cls=sc, best_centroid=max((v, k) for k, v in sc.items() if k != "DCH"))
        print(tag, json.dumps(res["runs"][tag]), flush=True)
    json.dump(res, open(f"{OUT}/F9_raw.json", "w"), indent=1, default=float); print("DONE", flush=True)
