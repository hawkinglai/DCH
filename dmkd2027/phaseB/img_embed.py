import sys, os, time, hashlib, numpy as np, torch; sys.dont_write_bytecode = True
O = os.path.dirname(os.path.abspath(__file__)); MODEL, ds, sp, r, R = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); D = os.environ["DCH_DATA"]; W = O + "/imgfeat"; os.makedirs(W, exist_ok=True); t0 = time.time()
os.environ["HF_HOME"] = O + "/dl/hf" if MODEL in ("siglip", "cnx_fcmae") else os.path.expanduser("~/.cache/huggingface"); os.environ["HF_HUB_OFFLINE"] = "1"
from PIL import Image; from torch.utils.data import Dataset, DataLoader
if ds == "cifar": from torchvision.datasets import CIFAR100; B = CIFAR100(D + "/datasets", train=sp == "train", download=False); lab = np.asarray(B.targets); ref = np.load(f"{D}/labels/cifar100_{'train' if sp == 'train' else 'val'}.npy"); get = lambda i: B[i][0]
else:
    C = D + "/datasets/CUB_200_2011/"; rd = lambda f: {int(a): b for a, b in (l.split() for l in open(C + f))}; pa, la, tr = rd("images.txt"), rd("image_class_labels.txt"), rd("train_test_split.txt"); ids = sorted(i for i in pa if int(tr[i]) == (sp == "train")); lab = np.array([int(la[i]) - 1 for i in ids]); ref = np.load(f"{D}/labels/cub_{'train' if sp == 'train' else 'val'}.npy"); get = lambda i: Image.open(C + "images/" + pa[ids[i]])
assert np.array_equal(lab, ref), "image order differs from the label file"
if MODEL == "siglip":
    from transformers import SiglipVisionModel, SiglipImageProcessor
    m = SiglipVisionModel.from_pretrained("google/siglip-so400m-patch14-384", dtype=torch.float16).cuda().eval(); pr = SiglipImageProcessor.from_pretrained("google/siglip-so400m-patch14-384"); tf = lambda im: pr(images=im, return_tensors="pt")["pixel_values"][0]; enc = lambda x: m(pixel_values=x.half()).pooler_output
else:
    import timm; from timm.data import resolve_model_data_config, create_transform
    m = timm.create_model({"cnx_ft": "convnextv2_large.fcmae_ft_in22k_in1k_384", "cnx_fcmae": "convnextv2_large.fcmae"}[MODEL], pretrained=True, num_classes=0).cuda().eval().half(); tf = create_transform(**resolve_model_data_config(m), is_training=False); enc = lambda x: m(x.half())
idx = np.arange(len(lab))[len(lab) * r // R: len(lab) * (r + 1) // R]
class Dt(Dataset):
    def __len__(s): return len(idx)
    def __getitem__(s, k): return tf(get(int(idx[k])).convert("RGB"))
out = []
with torch.no_grad():
    for x in DataLoader(Dt(), batch_size=96, num_workers=7, shuffle=False): out.append(enc(x.cuda(non_blocking=True)).float().cpu().numpy())
f = np.concatenate(out); assert np.isfinite(f).all() and len(f) == len(idx); np.save(f"{W}/{MODEL}_{ds}_{sp}_{r}of{R}.npy", f); print("DONE", MODEL, ds, sp, r, f.shape, f"{time.time() - t0:.0f}s", flush=True)
