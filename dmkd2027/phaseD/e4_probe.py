"""E4 (RULES_05 E4 + amendment 2 §2): linear probe on frozen fused features, 5-fold OOF logits on train, val logits = mean of the 5 fold models.
Usage: CUDA_VISIBLE_DEVICES=<idle gpu> python e4_probe.py {cifar|imagenet}. Writes work/e4_<ds>_{oof,val}.npy (float32 logits) and e4_<ds>_probe.json."""
import sys, os, json, time, numpy as np, torch, torch.nn.functional as F; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); W = H + "/work"; os.makedirs(W, exist_ok=True); sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2")
from pcfh_split import folds
from sklearn.model_selection import train_test_split
D = os.environ["DCH_DATA"]; ds = sys.argv[1]; dev = "cuda:0"
NAME, K, BS = {"cifar": ("cifar100", 100, 256), "imagenet": ("imagenet", 1000, 4096)}[ds]; EPOCHS, LR, WDS = 30, 1e-3, (0.0, 1e-4, 1e-3)
def labels():
    if ds == "imagenet": z = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz"); return z["yt"].astype(np.int64), z["yv"].astype(np.int64)
    return np.load(f"{D}/labels/cifar100_train.npy").astype(np.int64), np.load(f"{D}/labels/cifar100_val.npy").astype(np.int64)
def load(split):
    parts = []
    for r in ("dinov2", "clipvitL14"):
        X = np.load(f"{D}/representations/{r}/{NAME}_{split}.npy", mmap_mode="r"); T = torch.empty(X.shape, dtype=torch.float32, device=dev)
        for s in range(0, len(X), 65536): T[s:s + 65536] = F.normalize(torch.from_numpy(np.array(X[s:s + 65536], np.float32)).to(dev), dim=1)
        parts.append(T)
    return torch.cat(parts, 1)
def train(X, y, idx, wd):
    torch.manual_seed(0); g = torch.Generator(device="cpu").manual_seed(0); m = torch.nn.Linear(X.shape[1], K).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=wd); it = torch.from_numpy(idx).to(dev); losses = []
    for ep in range(EPOCHS):
        perm = it[torch.randperm(len(it), generator=g).to(dev)]; tot = 0.0
        for s in range(0, len(perm), BS):
            b = perm[s:s + BS]; loss = F.cross_entropy(m(X[b]), y[b]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += float(loss) * len(b)
        losses.append(tot / len(perm))
    return m, losses
@torch.no_grad()
def logits(m, X, idx=None):
    out = []; ii = torch.arange(len(X), device=dev) if idx is None else torch.from_numpy(idx).to(dev)
    for s in range(0, len(ii), 65536): out.append(m(X[ii[s:s + 65536]]).float())
    return torch.cat(out)
if __name__ == "__main__":
    t0 = time.time(); yt, yv = labels(); X, V = load("train"), load("val"); y = torch.from_numpy(yt).to(dev); print(ds, "features", tuple(X.shape), tuple(V.shape), f"{time.time() - t0:.0f}s", flush=True)
    oof = torch.zeros(len(yt), K, device=dev); val = torch.zeros(len(yv), K, device=dev); info = dict(ds=ds, batch=BS, epochs=EPOCHS, lr=LR, folds=[])
    for f, hold in enumerate(folds(yt)):
        hold = np.asarray(hold); fit = np.setdiff1d(np.arange(len(yt)), hold); a, b = train_test_split(fit, test_size=0.1, stratify=yt[fit], random_state=0); acc = {}
        for wd in WDS: m, _ = train(X, y, a, wd); acc[wd] = float((logits(m, X, b).argmax(1) == y[torch.from_numpy(b).to(dev)]).float().mean())
        wd = max(WDS, key=lambda w: (acc[w], -WDS.index(w))); m, losses = train(X, y, fit, wd); lo = logits(m, X, hold); oof[torch.from_numpy(hold).to(dev)] = lo; lv = logits(m, V); val += lv / 5
        fa = float((lo.argmax(1) == y[torch.from_numpy(hold).to(dev)]).float().mean()); va = float((lv.argmax(1).cpu().numpy() == yv).mean())
        info["folds"].append(dict(fold=f, holdout_acc=acc, wd=wd, loss_first=losses[0], loss_last=losses[-1], loss_ep25=losses[24], oof_acc=fa, val_acc_fold_model=va)); print(ds, "fold", f, "holdout", acc, "wd", wd, "loss", round(losses[0], 4), "->", round(losses[-1], 4), "oof", round(fa, 4), "val", round(va, 4), f"{time.time() - t0:.0f}s", flush=True)
    op, vp = oof.argmax(1).cpu().numpy(), val.argmax(1).cpu().numpy(); info.update(oof_acc=float((op == yt).mean()), val_acc=float((vp == yv).mean()), oof_macro=float(np.mean([(op[yt == c] == c).mean() for c in range(K)])), seconds=time.time() - t0)
    np.save(f"{W}/e4_{ds}_oof.npy", oof.cpu().numpy()); np.save(f"{W}/e4_{ds}_val.npy", val.cpu().numpy()); json.dump(info, open(f"{H}/e4_{ds}_probe.json", "w"), indent=1); print("E4_PROBE_DONE", ds, info["oof_acc"], info["val_acc"], f"{time.time() - t0:.0f}s", flush=True)
