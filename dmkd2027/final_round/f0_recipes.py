"""F0 (FINAL_ROUND_SPEC_2026-12-11): which DINOv2 / CLIP preprocessing produced each stored 2D feature file.
For the first 32 training rows of each file, re-extract the same images in fp32 (TF32 off) with
DINOv2 recipe A = Resize(518,bicubic)->CenterCrop(518) and recipe B = Resize(256,bicubic)->CenterCrop(224),
and CLIP ViT-L/14 with its own preprocess; report cosine to the stored rows.
Image order per file: ImageNet = torchvision ImageFolder on ILSVRC2012/train (TURTLE get_datasets);
CIFAR-100 = torchvision CIFAR100 train (TURTLE); CUB = sorted train image ids (extract_cub_features.py);
iNat21 = first paths recorded by PCFH v16_inat21_feature_reextract_audit (torchvision INaturalist index order).
Usage: CUDA_VISIBLE_DEVICES=<idle> python f0_recipes.py
"""
import os, sys, json, time
import numpy as np, torch
from PIL import Image
from torchvision import transforms, datasets as dsets
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
D = os.environ["DCH_DATA"]; OUT = os.environ["DCH_WORK"] + "/final_round/F0"; os.makedirs(OUT, exist_ok=True)
dev = "cuda:0"; N = 32
NORM = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
def tf(res, crop):
    return transforms.Compose([transforms.Resize(res, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(crop), transforms.ToTensor(), NORM])
REC = {"518": tf(518, 518), "256_224": tf(256, 224)}

def images(name):
    if name == "imagenet":
        ds = dsets.ImageFolder(f"{D}/datasets/ILSVRC2012/train"); return [Image.open(ds.samples[i][0]).convert("RGB") for i in range(N)], [ds.samples[i][1] for i in range(N)]
    if name == "cifar100":
        ds = dsets.CIFAR100(f"{D}/datasets", train=True, download=False); return [ds[i][0].convert("RGB") for i in range(N)], [ds[i][1] for i in range(N)]
    if name == "cub":
        C = f"{D}/datasets/CUB_200_2011"
        p = dict(l.split() for l in open(f"{C}/images.txt")); lab = dict(l.split() for l in open(f"{C}/image_class_labels.txt")); tr = dict(l.split() for l in open(f"{C}/train_test_split.txt"))
        ids = sorted([int(i) for i in p if tr[i] == "1"])[:N]; return [Image.open(f"{C}/images/{p[str(i)]}").convert("RGB") for i in ids], [int(lab[str(i)]) - 1 for i in ids]
    if name == "inat21":
        a = json.load(open(sorted(__import__("glob").glob(os.environ["DCH_PCFH"] + "/outputs/v16_inat21_feature_reextract_audit/*.json"))[0]))
        paths = a["first_10_train_paths"]  # only 10 recorded
        return [Image.open(f"{D}/datasets/iNat21/{q}").convert("RGB") for q in paths], None
    raise ValueError(name)

def cos(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True); b = b / np.linalg.norm(b, axis=1, keepdims=True); return (a * b).sum(1)

if __name__ == "__main__":
    t0 = time.time()
    dino = torch.hub.load(f"{D}/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False)
    mi, un = dino.load_state_dict(torch.load(f"{D}/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu"), strict=False); assert not mi
    dino = dino.float().to(dev).eval()
    import clip
    cm, cpre = clip.load(f"{D}/checkpoints/clip/ViT-L-14.pt", device=dev, jit=False); cm = cm.float().eval()
    res = {}
    for name in ("imagenet", "cifar100", "cub", "inat21"):
        imgs, labs = images(name); n = len(imgs)
        Sd = np.load(f"{D}/representations/dinov2/{name}_train.npy", mmap_mode="r"); Sc = np.load(f"{D}/representations/clipvitL14/{name}_train.npy", mmap_mode="r")
        r = dict(n=n, stored_dtype_dinov2=str(Sd.dtype), stored_dtype_clip=str(Sc.dtype), stored_shape_dinov2=list(Sd.shape))
        if labs is not None:
            ylab = np.load(f"{D}/labels/{name}_train.npy")[:n]; r["label_order_match"] = bool(np.array_equal(np.asarray(labs), ylab.astype(np.int64)))
        with torch.no_grad():
            for k, t in REC.items():
                f = dino(torch.stack([t(im) for im in imgs]).to(dev)).float().cpu().numpy(); c = cos(f, np.asarray(Sd[:n], np.float64))
                r[f"dinov2_{k}_cos_median"] = float(np.median(c)); r[f"dinov2_{k}_cos_min"] = float(c.min())
            f = cm.encode_image(torch.stack([cpre(im) for im in imgs]).to(dev)).float().cpu().numpy(); c = cos(f, np.asarray(Sc[:n], np.float64))
            r["clip_cos_median"] = float(np.median(c)); r["clip_cos_min"] = float(c.min())
        a, b = r["dinov2_518_cos_median"], r["dinov2_256_224_cos_median"]
        r["dinov2_recipe"] = "518" if a > 0.999 and a > b else ("256_224" if b > 0.999 and b > a else "undetermined")
        res[name] = r; print(name, json.dumps(r), f"{time.time() - t0:.0f}s", flush=True)
    res["_meta"] = dict(torch=torch.__version__, tf32=False, script="f0_recipes.py", provenance_no_gpu={
        "aircraft": "phaseD/feat_aircraft.py fp32 re-extraction, Resize 518 -> CenterCrop 518 (script)",
        "places365": "probes_20261206 extract_dino_shard.py, Resize 518 -> CenterCrop 518 (script)",
        "domainnet": "v3 extract_domainnet.py, Resize 256 -> CenterCrop 224 (script)",
        "nabirds": "v3 extract_nabirds.py, Resize 256 -> CenterCrop 224 (script)"})
    json.dump(res, open(f"{OUT}/F0_recipes.json", "w"), indent=1); print("DONE", f"{time.time() - t0:.0f}s")
