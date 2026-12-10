"""Extract fp32 DINOv2 ViT-g/14 (256->224) and CLIP ViT-L/14 features for NABirds official train split.
Usage:
  python extract_nabirds.py prep
  python extract_nabirds.py dinov2|clip SHARD_ID NUM_SHARDS GPU_ID
  python extract_nabirds.py merge NUM_SHARDS
"""
import sys, os, io, re, json, time, collections, yaml, numpy as np, pyarrow.parquet as pq
ROOT = os.environ["DCH_WORK"] + "/frozen_v3/data/nabirds"
DATA = os.environ["DCH_DATA"]
cmd = sys.argv[1]

def norm_name(s):
    return re.sub(r"\s+", " ", s.strip())

if cmd == "prep":
    classes = {int(l.split(" ", 1)[0]): l.split(" ", 1)[1].strip() for l in open(f"{ROOT}/classes.txt") if l.strip()}
    parent = {int(l.split()[0]): int(l.split()[1]) for l in open(f"{ROOT}/hierarchy.txt") if l.strip()}
    img_cls = {l.split()[0]: int(l.split()[1]) for l in open(f"{ROOT}/image_class_labels.txt") if l.strip()}
    img_tr = {l.split()[0]: int(l.split()[1]) for l in open(f"{ROOT}/train_test_split.txt") if l.strip()}
    cornell_leaves = sorted(set(img_cls.values()))
    tr_cnt_cornell = collections.Counter(img_cls[i] for i, t in img_tr.items() if t == 1)
    assert len(cornell_leaves) == 555

    readme = open(f"{ROOT}/hf_README.md").read()
    meta_yaml = yaml.safe_load(readme.split("---")[1])
    hf_names = {int(k): v for k, v in meta_yaml["dataset_info"]["features"][1]["dtype"]["class_label"]["names"].items()}
    assert len(hf_names) == 555

    cn_by_norm = {norm_name(classes[cid]): cid for cid in cornell_leaves}
    assert len(cn_by_norm) == 555
    hf_to_cornell = {}
    for hid in range(555):
        nm = hf_names[hid]
        m = re.search(r"\(ID:\s*(\d+)\)\s*$", nm)
        if m:
            cid = int(m.group(1))
            assert cid in cornell_leaves
            hf_to_cornell[hid] = cid
        else:
            hf_to_cornell[hid] = cn_by_norm[norm_name(nm)]
    assert len(set(hf_to_cornell.values())) == 555

    def path(n):
        p = [n]
        while n in parent and parent[n] != n:
            n = parent[n]; p.append(n)
        return list(reversed(p))

    pars = {}
    for d in (1, 2, 3):
        raw_anc = [path(hf_to_cornell[hid])[min(d, len(path(hf_to_cornell[hid])) - 1)] for hid in range(555)]
        uniq = sorted(set(raw_anc))
        idx_map = {a: i for i, a in enumerate(uniq)}
        pars[f"depth{d}"] = [idx_map[a] for a in raw_anc]
        print(f"NABirds depth {d}: {len(uniq)} groups", flush=True)

    ys, shard_counts = [], []
    for i in range(10):
        t = pq.read_table(f"{ROOT}/pq/train-{i:05d}-of-00010.parquet", columns=["label"])
        arr = np.asarray(t["label"].to_pylist(), dtype=np.int64)
        ys.append(arr); shard_counts.append(len(arr))
    y = np.concatenate(ys)
    hf_cnt = collections.Counter(y.tolist())
    assert all(hf_cnt[hid] == tr_cnt_cornell[hf_to_cornell[hid]] for hid in range(555)), "Count bijection failed!"
    assert len(y) == 23929 and len(np.unique(y)) == 555
    np.save(f"{ROOT}/train_y.npy", y)
    for k, v in pars.items():
        np.save(f"{ROOT}/par_{k}.npy", np.array(v, dtype=np.int64))
    json.dump(dict(N=int(len(y)), K=555, shard_counts=shard_counts,
                   groups={k: int(len(set(v))) for k, v in pars.items()}),
              open(f"{ROOT}/meta.json", "w"), indent=2)
    print(f"NABIRDS PREP OK: N={len(y)}, K=555, 555/555 count bijection verified!", flush=True)

elif cmd in ("dinov2", "clip"):
    import torch
    from PIL import Image
    from torchvision import transforms
    from torch.utils.data import Dataset, DataLoader
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sid, nsh, gpu = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    dev = f"cuda:{gpu}"
    t0 = time.time()
    meta = json.load(open(f"{ROOT}/meta.json"))
    N = meta["N"]
    a = (N * sid) // nsh
    b = (N * (sid + 1)) // nsh
    imgs = []
    off = 0
    for i, cnt in enumerate(meta["shard_counts"]):
        if off + cnt > a and off < b:
            tbl = pq.read_table(f"{ROOT}/pq/train-{i:05d}-of-00010.parquet", columns=["image"])
            col = tbl["image"].to_pylist()
            lo = max(0, a - off)
            hi = min(cnt, b - off)
            imgs.extend(col[lo:hi])
        off += cnt
    assert len(imgs) == (b - a)

    if cmd == "dinov2":
        m = torch.hub.load(DATA + "/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False)
        st = torch.load(DATA + "/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu")
        mi, un = m.load_state_dict(st, strict=False)
        assert not mi, f"DINOv2 missing keys: {mi}"
        m = m.float().to(dev).eval()
        tf = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        enc = m
        bs = 128
    else:
        import clip
        m, tf = clip.load(DATA + "/checkpoints/clip/ViT-L-14.pt", device=dev, jit=False)
        m = m.float().eval()
        enc = m.encode_image
        bs = 128

    class DS(Dataset):
        def __len__(self): return len(imgs)
        def __getitem__(self, i):
            item = imgs[i]
            raw = item["bytes"] if isinstance(item, dict) else item
            return tf(Image.open(io.BytesIO(raw)).convert("RGB"))

    dl = DataLoader(DS(), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
    feats = []
    with torch.no_grad():
        for x in dl:
            f = enc(x.to(dev, non_blocking=True)).float()
            f = torch.nn.functional.normalize(f, dim=1)
            feats.append(f.cpu().numpy())
    F = np.concatenate(feats, axis=0).astype(np.float32)
    assert len(F) == (b - a) and np.isfinite(F).all()
    np.save(f"{ROOT}/{cmd}_shard_{sid}of{nsh}.npy", F)
    print(f"DONE nabirds {cmd} shard {sid}/{nsh} (gpu {gpu}): {F.shape} in {time.time()-t0:.1f}s", flush=True)

elif cmd == "merge":
    nsh = int(sys.argv[2])
    y = np.load(f"{ROOT}/train_y.npy")
    for bb in ("dinov2", "clip"):
        F = np.concatenate([np.load(f"{ROOT}/{bb}_shard_{s}of{nsh}.npy") for s in range(nsh)], axis=0)
        assert len(F) == len(y) and np.isfinite(F).all()
        np.save(f"{ROOT}/{bb}_train.npy", F.astype(np.float32))
        print(f"MERGED nabirds {bb}: {F.shape}", flush=True)
