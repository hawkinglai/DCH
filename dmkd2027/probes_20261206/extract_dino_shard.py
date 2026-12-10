import sys, os, io, time, numpy as np, torch, pyarrow.parquet as pq
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

shard_id = int(sys.argv[1])
gpu_id = int(sys.argv[2])
dev = f"cuda:{gpu_id}"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DATA = os.environ["DCH_DATA"]
ROOT = os.environ["DCH_WORK"] + "/probes_20261206/places365"
t0 = time.time()

m = torch.hub.load(DATA + "/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False)
st = torch.load(DATA + "/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu")
m.load_state_dict(st, strict=False)
m = m.float().to(dev).eval()
tf = transforms.Compose([
    transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(518),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

tbl = pq.read_table(f"{ROOT}/pq/val_{shard_id}.parquet")
imgs_col = tbl["image"].to_pylist()
class DS(Dataset):
    def __len__(self): return len(imgs_col)
    def __getitem__(self, i):
        item = imgs_col[i]
        b = item["bytes"] if isinstance(item, dict) else item
        return tf(Image.open(io.BytesIO(b)).convert("RGB"))

dl = DataLoader(DS(), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
feats = []
with torch.no_grad():
    for i, x in enumerate(dl):
        f = m(x.to(dev, non_blocking=True)).float()
        f = torch.nn.functional.normalize(f, dim=1)
        feats.append(f.cpu().numpy())
        if (i + 1) % 50 == 0:
            print(f"shard {shard_id} (gpu {gpu_id}): {(i+1)*32}/{len(imgs_col)} [{time.time()-t0:.1f}s]", flush=True)
F = np.concatenate(feats).astype(np.float32)
np.save(f"{ROOT}/dinov2_shard_{shard_id}.npy", F)
print(f"DONE shard {shard_id}: {F.shape} in {time.time()-t0:.1f}s", flush=True)
