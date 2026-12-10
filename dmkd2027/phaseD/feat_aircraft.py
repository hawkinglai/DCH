"""RULES_05 A6: FGVC-Aircraft fp32 features (DINOv2 ViT-g/14, CLIP ViT-L/14), official trainval / test split, labels = index in variants.txt.
Writes features and the variant/family/manufacturer tables; coarse tables are only written, never used here. Usage: feat_aircraft.py dinov2|clip GPU"""
import sys, os, json, time, numpy as np, torch; sys.dont_write_bytecode = True
from PIL import Image
D = os.environ["DCH_DATA"]; R = D + "/datasets/aircraft_raw/fgvc-aircraft-2013b/data"; O = os.path.dirname(os.path.abspath(__file__)) + "/feat/aircraft"; os.makedirs(O, exist_ok=True)
which = sys.argv[1]; gpu = sys.argv[2] if len(sys.argv) > 2 else "0"; dev = f"cuda:{gpu}"; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
V = [l.strip() for l in open(R + "/variants.txt") if l.strip()]; assert len(V) == 100 and V == sorted(V)
def rows(level, split): return [l.rstrip("\n").split(" ", 1) for l in open(f"{R}/images_{level}_{split}.txt") if l.strip()]
def split(sp):
    v = rows("variant", sp); f = dict(rows("family", sp)); m = dict(rows("manufacturer", sp)); ids = [a for a, _ in v]; y = np.array([V.index(b) for _, b in v]); return ids, y, [f[i] for i in ids], [m[i] for i in ids]
if which == "tables":
    out = {}
    for sp in ("trainval", "test"):
        ids, y, fam, man = split(sp); np.save(f"{O}/{sp}_y.npy", y); json.dump(ids, open(f"{O}/{sp}_ids.json", "w")); out[sp] = (y, fam, man)
    vf, vm = {}, {}
    for sp in out:
        for yy, a, b in zip(*out[sp]): vf.setdefault(V[yy], set()).add(a); vm.setdefault(V[yy], set()).add(b)
    assert all(len(s) == 1 for s in vf.values()) and all(len(s) == 1 for s in vm.values()), "variant -> family/manufacturer not functional"
    json.dump(dict(variants=V, family={k: s.pop() for k, s in vf.items()}, manufacturer={k: s.pop() for k, s in vm.items()}), open(O + "/hierarchy.json", "w"), indent=1); print("tables ok", {sp: len(out[sp][0]) for sp in out}); sys.exit()
t0 = time.time()
if which == "dinov2":
    from torchvision import transforms
    m = torch.hub.load(D + "/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False); st = torch.load(D + "/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu"); mi, un = m.load_state_dict(st, strict=False); print("dinov2 missing", len(mi), "unexpected", len(un), flush=True); assert not mi
    m = m.float().to(dev).eval(); tf = transforms.Compose([transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(518), transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]); enc = m
else:
    import clip
    m, tf = clip.load(D + "/checkpoints/clip/ViT-L-14.pt", device=dev, jit=False); m = m.float().eval(); enc = m.encode_image
for sp in ("trainval", "test"):
    ids, y, _, _ = split(sp); F = []
    with torch.no_grad():
        for s in range(0, len(ids), 32):
            x = torch.stack([tf(Image.open(f"{R}/images/{i}.jpg").convert("RGB")) for i in ids[s:s + 32]]).to(dev); f = enc(x).float(); F.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
    F = np.concatenate(F).astype(np.float32); assert np.isfinite(F).all(); np.save(f"{O}/{which}_{sp}.npy", F); print(which, sp, F.shape, f"{time.time() - t0:.0f}s", flush=True)
print("DONE", which, f"{time.time() - t0:.0f}s")
