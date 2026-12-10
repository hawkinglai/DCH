"""Extract fp32 DINOv2 ViT-g/14 (256->224) and CLIP ViT-L/14 features for DomainNet official train split (all 6 domains).
Usage:
  python extract_domainnet.py prep
  python extract_domainnet.py dinov2|clip SHARD_ID NUM_SHARDS GPU_ID
  python extract_domainnet.py merge NUM_SHARDS
"""
import sys, os, io, re, json, time, numpy as np, pyarrow.parquet as pq
ROOT = os.environ["DCH_WORK"] + "/frozen_v3/data/domainnet"
DATA = os.environ["DCH_DATA"]
cmd = sys.argv[1]

if cmd == "prep":
    readme = open(f"{ROOT}/hf_README.md").read()
    # Parse label names only (stop before "name: domain")
    lbl_sec = readme[:readme.find("- name: domain")]
    hf_names = {}
    for m in re.finditer(r"^\s+\x27(\d+)\x27:\s+(.+)$", lbl_sec, re.M):
        hf_names[int(m.group(1))] = m.group(2).strip()
    assert len(hf_names) == 345, f"Expected 345 DomainNet classes, got {len(hf_names)}"

    cls_to_divs = json.load(open(f"{ROOT}/divisions_official.json"))
    all_divs = sorted(set(d for ds in cls_to_divs.values() for d in ds))
    div_id = {d: i for i, d in enumerate(all_divs)}
    assert len(all_divs) == 24

    # Map HF class index 0..344 -> official division(s)
    leaves_primary, truth_primary = [], []
    truth_tool, truth_office = [], []
    leaves_no_others, truth_no_others = [], []
    dups = []
    for cid in range(345):
        nm = hf_names[cid].replace("_", " ")
        if nm == "The Great Wall of China":
            nm = "The Great Wall"
        assert nm in cls_to_divs, f"Missing class in Peng 2019 table: {nm}"
        ds = cls_to_divs[nm]
        if len(ds) == 1:
            did = div_id[ds[0]]
            leaves_primary.append(cid)
            truth_primary.append(did)
            truth_tool.append(did)
            truth_office.append(did)
            if ds[0] != "Others":
                leaves_no_others.append(cid)
                truth_no_others.append(did)
        else:
            dups.append((cid, nm, ds))
            assert set(ds) == {"Tool", "Office"}, f"Unexpected dup divs: {nm} -> {ds}"
            truth_tool.append(div_id["Tool"])
            truth_office.append(div_id["Office"])
            leaves_no_others.append(cid)  # Wait: keep no_others consistent with primary (exclude dups + Others)
    # Fix leaves_no_others to strictly be primary minus Others
    leaves_no_others = [c for c, t in zip(leaves_primary, truth_primary) if all_divs[t] != "Others"]
    truth_no_others = [t for t in truth_primary if all_divs[t] != "Others"]

    ys, doms, shard_counts = [], [], []
    for i in range(3):
        t = pq.read_table(f"{ROOT}/pq/train-{i:05d}-of-00003.parquet", columns=["label", "domain"])
        yl = np.asarray(t["label"].to_pylist(), dtype=np.int64)
        dl = np.asarray(t["domain"].to_pylist(), dtype=np.int64)
        ys.append(yl); doms.append(dl); shard_counts.append(len(yl))
    y = np.concatenate(ys); dom = np.concatenate(doms)
    assert len(y) == 409832 and len(np.unique(y)) == 345
    np.save(f"{ROOT}/train_y.npy", y)
    np.save(f"{ROOT}/train_domain.npy", dom)
    refs_meta = dict(
        N=int(len(y)), K=345, shard_counts=shard_counts,
        domain_counts=np.bincount(dom, minlength=6).tolist(),
        divisions=all_divs, duplicates=dups,
        primary=dict(leaves=leaves_primary, truth=truth_primary, k=24),
        sens_tool=dict(leaves=list(range(345)), truth=truth_tool, k=24),
        sens_office=dict(leaves=list(range(345)), truth=truth_office, k=24),
        sens_no_others=dict(leaves=leaves_no_others, truth=truth_no_others, k=23),
    )
    json.dump(refs_meta, open(f"{ROOT}/meta.json", "w"), indent=2)
    print(f"DOMAINNET PREP OK: N={len(y)}, K=345, primary={len(leaves_primary)} classes/24 divs, dups={dups}, doms={refs_meta["domain_counts"]}", flush=True)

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
        bs = 256

    # Stream parquet row-groups overlapping [a, b) so RAM stays low!
    feats = []
    done = 0
    off = 0
    for i in range(3):
        pf = pq.ParquetFile(f"{ROOT}/pq/train-{i:05d}-of-00003.parquet")
        for rg in range(pf.num_row_groups):
            cnt = pf.metadata.row_group(rg).num_rows
            if off + cnt > a and off < b:
                tbl = pf.read_row_group(rg, columns=["image"])
                col = tbl["image"].to_pylist()
                lo = max(0, a - off)
                hi = min(cnt, b - off)
                sub_imgs = col[lo:hi]
                class DS(Dataset):
                    def __len__(self): return len(sub_imgs)
                    def __getitem__(self, j):
                        item = sub_imgs[j]
                        raw = item["bytes"] if isinstance(item, dict) else item
                        return tf(Image.open(io.BytesIO(raw)).convert("RGB"))
                dl = DataLoader(DS(), batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
                with torch.no_grad():
                    for x in dl:
                        f = enc(x.to(dev, non_blocking=True)).float()
                        f = torch.nn.functional.normalize(f, dim=1)
                        feats.append(f.cpu().numpy())
                done += len(sub_imgs)
                if done % 5000 < len(sub_imgs):
                    print(f"domainnet {cmd} shard {sid}/{nsh} (gpu {gpu}): {done}/{b-a} [{time.time()-t0:.1f}s]", flush=True)
            off += cnt

    F = np.concatenate(feats, axis=0).astype(np.float32)
    assert len(F) == (b - a) and np.isfinite(F).all()
    np.save(f"{ROOT}/{cmd}_shard_{sid}of{nsh}.npy", F)
    print(f"DONE domainnet {cmd} shard {sid}/{nsh} (gpu {gpu}): {F.shape} in {time.time()-t0:.1f}s", flush=True)

elif cmd == "merge":
    nsh = int(sys.argv[2])
    y = np.load(f"{ROOT}/train_y.npy")
    for bb in ("dinov2", "clip"):
        F = np.concatenate([np.load(f"{ROOT}/{bb}_shard_{s}of{nsh}.npy") for s in range(nsh)], axis=0)
        assert len(F) == len(y) and np.isfinite(F).all()
        np.save(f"{ROOT}/{bb}_train.npy", F.astype(np.float32))
        print(f"MERGED domainnet {bb}: {F.shape}", flush=True)
