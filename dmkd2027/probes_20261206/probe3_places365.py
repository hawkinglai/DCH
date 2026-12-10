"""Probe 3: Fresh Multi-Domain Visual Benchmark — Places365 (365 scene classes, 36.5k images,
official MIT Level-1 [3 groups, 332 unique classes] & Level-2 [15 groups, 302 unique classes] hierarchy).
Zero ImageNet-1K class overlap; completely unseen during method development!
Usage:
  probe3_places365.py extract dinov2 3
  probe3_places365.py extract clip 4
  probe3_places365.py eval 3
"""
import sys, os, csv, json, time
sys.dont_write_bytecode = True
import numpy as np
import torch
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

A2 = os.environ["DCH_WORK"] + "/phaseA2"
PB = os.environ["DCH_WORK"] + "/phaseB"
DATA = os.environ["DCH_DATA"]
ROOT = os.environ["DCH_WORK"] + "/probes_20261206/places365"
sys.path.insert(0, A2)
sys.path.insert(0, PB + "/eval3d")

from dch2.core import ipf, normalise, tree_labels, nmi
from dch2.frozen import labels_at, q_from
from eval3d import induced

def l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

def rn(p):
    return p / np.maximum(p.sum(1, keepdims=True), 1e-300)

def load_places_meta():
    # Official categories_places365.txt -> list of 365 names ordered by class id 0..364
    cats = {}
    for line in open(f"{ROOT}/categories_places365.txt"):
        if line.strip():
            name, cid = line.strip().split()
            cats[int(cid)] = name
    K = len(cats)
    assert K == 365

    # Official places365_val.txt -> (filename, cid)
    fnames, ys = [], []
    for line in open(f"{ROOT}/places365_val.txt"):
        if line.strip():
            fn, cid = line.strip().split()
            fnames.append(fn)
            ys.append(int(cid))
    y = np.array(ys, dtype=np.int64)

    # Official MIT scene_hierarchy.csv -> Level-1 (3 groups) & Level-2 (16 groups)
    rows = list(csv.reader(open(f"{ROOT}/scene_hierarchy.csv")))
    hmap = {}
    for r in rows[2:]:
        cname = r[0].strip().strip("'")
        l1 = [int(x) for x in r[1:4]]
        l2_ = [int(x) for x in r[4:20]]
        hmap[cname] = (l1, l2_)

    par_l1 = np.full(K, -1, dtype=np.int64)
    par_l2_raw = np.full(K, -1, dtype=np.int64)
    for cid in range(K):
        l1, l2_ = hmap[cats[cid]]
        if sum(l1) == 1:
            par_l1[cid] = int(np.argmax(l1))
        if sum(l2_) == 1:
            par_l2_raw[cid] = int(np.argmax(l2_))
    # Compact Level-2 group IDs keeping groups with >= 2 classes
    valid_l2 = [g for g in sorted(set(par_l2_raw)) if g >= 0 and (par_l2_raw == g).sum() >= 2]
    par_l2 = np.array([valid_l2.index(g) if g in valid_l2 else -1 for g in par_l2_raw], dtype=np.int64)
    return fnames, y, par_l1, par_l2

def extract(which, gpu_id):
    import io, glob, pyarrow.parquet as pq
    dev = f"cuda:{gpu_id}"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pq_files = sorted(glob.glob(f"{ROOT}/pq/val_*.parquet"))
    assert len(pq_files) == 5, pq_files
    t0 = time.time()
    if which == "dinov2":
        from torchvision import transforms
        m = torch.hub.load(DATA + "/checkpoints/dinov2/facebookresearch_dinov2_main", "dinov2_vitg14", source="local", pretrained=False)
        st = torch.load(DATA + "/checkpoints/dinov2/checkpoints/dinov2_vitg14_pretrain.pth", map_location="cpu")
        mi, un = m.load_state_dict(st, strict=False)
        assert not mi
        m = m.float().to(dev).eval()
        tf = transforms.Compose([
            transforms.Resize(518, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(518),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        enc = m
        bs = 64
    else:
        import clip
        m, tf = clip.load(DATA + "/checkpoints/clip/ViT-L-14.pt", device=dev, jit=False)
        m = m.float().eval()
        enc = m.encode_image
        bs = 128

    feats, ys = [], []
    with torch.no_grad():
        for pf in pq_files:
            tbl = pq.read_table(pf)
            imgs_col = tbl["image"].to_pylist()
            lbls_col = tbl["label"].to_pylist()
            ys.extend(lbls_col)
            for s in range(0, len(imgs_col), bs):
                batch_imgs = []
                for item in imgs_col[s:s+bs]:
                    b = item["bytes"] if isinstance(item, dict) else item
                    batch_imgs.append(tf(Image.open(io.BytesIO(b)).convert("RGB")))
                x = torch.stack(batch_imgs).to(dev)
                f = enc(x).float()
                f = torch.nn.functional.normalize(f, dim=1)
                feats.append(f.cpu().numpy())
            print(f"{which}: finished {os.path.basename(pf)} (total {len(ys)}) [{time.time()-t0:.1f}s]", flush=True)
    F = np.concatenate(feats).astype(np.float32)
    y = np.array(ys, dtype=np.int64)
    assert F.shape[0] == len(y) == 36500 and np.isfinite(F).all(), (F.shape, len(y))
    np.save(f"{ROOT}/val_y.npy", y)
    np.save(f"{ROOT}/{which}_val.npy", F)
    print(f"DONE {which}: shape={F.shape}, unique_y={len(np.unique(y))} in {time.time()-t0:.1f}s", flush=True)

def evaluate_places(gpu_id):
    device = torch.device(f"cuda:{gpu_id}")
    _, _, par_l1, par_l2 = load_places_meta()
    y = np.load(f"{ROOT}/val_y.npy")
    K = 365
    xd = l2(np.load(f"{ROOT}/dinov2_val.npy"))
    xc = l2(np.load(f"{ROOT}/clip_val.npy"))
    # Sanity-check label alignment with CLIP text prototypes for categories_places365.txt
    import clip
    cm, _ = clip.load(DATA + "/checkpoints/clip/ViT-L-14.pt", device=device, jit=False)
    cm = cm.float().eval()
    cats = {}
    for line in open(f"{ROOT}/categories_places365.txt"):
        if line.strip():
            nm, cid = line.strip().split()
            cats[int(cid)] = nm.split("/", 2)[-1].replace("_", " ").replace("/", " ")
    prompts = [f"a photo of a {cats[i]}" for i in range(K)]
    with torch.no_grad():
        tok = clip.tokenize(prompts).to(device)
        tf_txt = torch.nn.functional.normalize(cm.encode_text(tok).float(), dim=1).cpu().numpy()
    zs_acc = float(((xc @ tf_txt.T).argmax(1) == y).mean())
    print(f"LABEL ALIGNMENT SANITY CHECK — CLIP zero-shot top-1 acc vs categories_places365.txt: {zs_acc:.4f}", flush=True)
    assert zs_acc > 0.35, f"Label mismatch suspected! zs_acc={zs_acc}"
    del cm, tok, tf_txt
    torch.cuda.empty_cache()
    Xs = [xd, xc]
    refs = {"L1_3grp": par_l1, "L2_15grp": par_l2}
    print(f"Places365 loaded: N={len(y)}, K={K}, L1_scored={(par_l1>=0).sum()} ({par_l1.max()+1} grps), L2_scored={(par_l2>=0).sum()} ({par_l2.max()+1} grps)", flush=True)

    # Backbone spreads (sigma_s AND Delta_s)
    sigmas, gaps = [], []
    rng = np.random.default_rng(0)
    idx_s = rng.choice(len(y), 5000, replace=False)
    for X in Xs:
        sub = torch.from_numpy(X[idx_s]).to(device)
        S = sub @ sub.T
        iu = torch.triu_indices(len(sub), len(sub), offset=1, device=device)
        v = S[iu[0], iu[1]]
        sigmas.append((float(v.mean().item()), float(v.std().item())))
        # Delta_s against full bank on 2000 sub-queries
        sub2 = np.sort(rng.choice(len(y), 2000, replace=False))
        xq = torch.from_numpy(X[sub2]).to(device)
        xm = torch.from_numpy(X).to(device)
        Sf = xq @ xm.T
        Sf[torch.arange(len(sub2), device=device), torch.from_numpy(sub2).to(device)] = -float("inf")
        smax = Sf.max(dim=1).values
        smean = torch.where(torch.isfinite(Sf), Sf, torch.zeros_like(Sf)).sum(dim=1) / torch.isfinite(Sf).sum(dim=1)
        gaps.append(float(torch.median(smax - smean).item()))
        del sub, S, v, xq, xm, Sf
    print("Backbone (mu_cos, sigma_s):", [(round(m, 4), round(s, 4)) for m, s in sigmas], flush=True)
    print("Backbone Delta_s:", [round(g, 4) for g in gaps], flush=True)

    def score_all(L):
        o = {}
        for rname, par in refs.items():
            sc = par >= 0
            Kc = int(par[sc].max()) + 1
            lab = induced(L, sc, Kc)
            o[rname] = float(nmi(par[sc], lab))
        o["mean"] = float(np.mean([o[r] for r in refs]))
        return o

    def get_parts(L):
        parts = {}
        for rname, par in refs.items():
            sc = par >= 0
            Kc = int(par[sc].max()) + 1
            parts[rname] = (par[sc], induced(L, sc, Kc))
        return parts

    # Centroids (all 5 variants x 2 fusions)
    def centroid_trees():
        def from_C(C, mu):
            T = {}
            Cn = l2(C)
            Sp = Cn @ Cn.T
            T["plain"] = tree_labels(Sp)
            Cc = l2(C - mu[None, :])
            T["mean_centered"] = tree_labels(Cc @ Cc.T)
            Zw = linkage(Cn, method="ward")
            T["Ward"] = {k: fcluster(Zw, k, "maxclust") - 1 for k in range(K, 1, -1)}
            Zmw = linkage(Cc, method="ward")
            T["MC_Ward"] = {k: fcluster(Zmw, k, "maxclust") - 1 for k in range(K, 1, -1)}
            knn = min(10, K - 1)
            r = np.sort(np.where(np.eye(K, dtype=bool), -9.0, Sp), axis=1)[:, -knn:].mean(1)
            T["CSLS"] = tree_labels(2.0 * Sp - r[:, None] - r[None, :])
            return T
        cnt = np.bincount(y, minlength=K).astype(np.float64)
        out = {}
        Xsc = l2(np.concatenate(Xs, axis=1))
        Csc = np.zeros((K, Xsc.shape[1]), dtype=np.float64)
        np.add.at(Csc, y, Xsc)
        Csc /= cnt[:, None]
        for k, v in from_C(Csc, Csc.mean(0)).items():
            out[f"sc_{k}"] = v
        Cs = []
        for X in Xs:
            C = np.zeros((K, X.shape[1]), dtype=np.float64)
            np.add.at(C, y, X)
            C /= cnt[:, None]
            Cs.append(l2(C))
        Cbb = np.concatenate(Cs, axis=1) / np.sqrt(2.0)
        for k, v in from_C(Cbb, Cbb.mean(0)).items():
            out[f"bb_{k}"] = v
        return out

    ctrees = centroid_trees()
    cscores = {k: score_all(L) for k, L in ctrees.items()}
    print("\n=== Places365 Centroids (All 10 variants) ===", flush=True)
    for k, sc in sorted(cscores.items(), key=lambda kv: -kv[1]["mean"]):
        print(f"  {k:18s}: mean={sc['mean']:.4f}  L1(3)={sc['L1_3grp']:.4f}  L2(15)={sc['L2_15grp']:.4f}", flush=True)

    @torch.no_grad()
    def gpu_probs(X_np, gamma, block=2048):
        x = torch.from_numpy(X_np).to(device)
        ym = torch.from_numpy(y).to(device, dtype=torch.long)
        N = len(X_np)
        P = np.empty((N, K), dtype=np.float32)
        for s in range(0, N, block):
            e = min(N, s + block)
            B = e - s
            sim = x[s:e] @ x.T
            sim[torch.arange(B, device=device), torch.arange(s, e, device=device)] = -float("inf")
            mx = sim.max(dim=1, keepdim=True).values
            w = torch.exp(float(gamma) * (sim - mx))
            Z = torch.zeros((B, K), device=device, dtype=torch.float32)
            Z.scatter_add_(1, ym.unsqueeze(0).expand_as(w), w)
            P[s:e] = (Z / torch.clamp(Z.sum(dim=1, keepdim=True), min=1e-30)).cpu().numpy()
        del x, ym
        return P

    def build_trees(Qsum, n, pi):
        act = np.flatnonzero(n > 0)
        emp = np.flatnonzero(n == 0)
        A = len(act)
        Q = q_from(Qsum, n)
        out = {}
        def attach(Z, Rh):
            sub = Rh[np.ix_(act, emp)]
            host = np.zeros(len(emp), dtype=np.int64)
            for j, e in enumerate(emp):
                v = sub[:, j]
                host[j] = int(np.argmax(v)) if v.max() > 0 else int(np.argmax(Q[act, e]))
            L = {}
            for k in range(A, 1, -1):
                la = fcluster(Z, t=k, criterion="maxclust") - 1
                lab = np.empty(K, dtype=np.int64)
                lab[act] = la
                lab[emp] = la[host]
                L[k] = lab
            return L

        for null_name in ("QI-micro", "QI-macro", "Global-Prior", "Log-Lift", "none"):
            R = np.zeros((K, K), dtype=np.float64)
            if null_name == "QI-micro":
                T = Qsum[act].copy(); T[np.arange(A), act] = 0.0
                E, _ = ipf((T, act))
                R[act] = np.maximum(Q[act] - E / n[act, None], 0.0)
            elif null_name == "QI-macro":
                T = Q[act].copy(); T[np.arange(A), act] = 0.0
                E, _ = ipf((T, act))
                R[act] = np.maximum(Q[act] - E, 0.0)
            elif null_name == "Global-Prior":
                R = np.maximum(Q - pi[None, :], 0.0)
            elif null_name == "Log-Lift":
                R = np.maximum(np.log((Q + 1e-12) / (pi[None, :] + 1e-12)), 0.0)
            else:
                R = Q.copy()
            np.fill_diagonal(R, 0.0); R[n == 0] = 0.0
            Rh = normalise(R, "row-L2")
            Ra = Rh[np.ix_(act, act)]
            S = 0.5 * (Ra + Ra.T); np.fill_diagonal(S, 1.0)
            hi = S[~np.eye(A, dtype=bool)].max()
            S_sc = S / hi if hi > 1e-12 else S.copy(); np.fill_diagonal(S_sc, 1.0)
            d = np.maximum(1.0 - S_sc, 0.0); np.fill_diagonal(d, 0.0)
            out[f"{null_name}|UPGMA"] = attach(linkage(squareform(d, checks=False), method="average"), Rh)
            if null_name == "QI-micro":
                out[f"{null_name}|WardD"] = attach(linkage(squareform(d, checks=False), method="ward"), Rh)
                Sp = S_sc.copy(); np.fill_diagonal(Sp, 0.0)
                Sp /= np.maximum(np.linalg.norm(Sp, axis=1, keepdims=True), 1e-12)
                out[f"{null_name}|WardS"] = attach(linkage(Sp, method="ward"), Rh)
        out["Raw|plain"] = tree_labels(Q)
        return out

    # Test fixed g=5, S1 (c=1.0, 2.0, 3.0), AND Delta_s (kappa=3.0, 4.0, 6.0, 8.0, 10.0)
    print("\n=== Places365 DCH & Nulls (Fixed g=5 + S1 + Delta_s) ===", flush=True)
    res_dch = {}
    dch_trees_keep = {}
    configs = (
        [("fixed_g5", [5.0, 5.0])]
        + [(f"S1_c={c}", [c / s for (_, s) in sigmas]) for c in (1.0, 2.0, 3.0)]
        + [(f"Dgap_k={kp}", [kp / g for g in gaps]) for kp in (3.0, 4.0, 6.0, 8.0, 10.0)]
    )
    for tag, gs in configs:
        Pd = gpu_probs(xd, gs[0])
        Pc = gpu_probs(xc, gs[1])
        P = rn(0.5 * (Pd.astype(np.float64) + Pc.astype(np.float64)))
        h = P.argmax(1)
        q = P.copy(); q[np.arange(len(P)), h] = 0.0; q /= np.maximum(q.sum(1, keepdims=True), 1e-300)
        Qsum = np.asarray(csr_matrix((np.ones(len(P)), (h, np.arange(len(P)))), shape=(K, len(P))) @ q)
        n = np.bincount(h, minlength=K).astype(np.float64)
        pi = P.mean(0)
        trees = build_trees(Qsum, n, pi)
        sc = {m: score_all(L) for m, L in trees.items()}
        res_dch[tag] = dict(gammas=[round(g, 2) for g in gs], A=int((n > 0).sum()), scores=sc)
        if tag in ("fixed_g5", "S1_c=2.0", "Dgap_k=4.0", "Dgap_k=8.0"):
            dch_trees_keep[tag] = trees
        print(f"\n[{tag}] g={[round(g,2) for g in gs]}, A={int((n>0).sum())}/{K}", flush=True)
        for m, s_ in sc.items():
            print(f"  {m:20s}: mean={s_['mean']:.4f}  L1(3)={s_['L1_3grp']:.4f}  L2(15)={s_['L2_15grp']:.4f}", flush=True)

    # Class-level bootstrap with Holm-Bonferroni vs all 10 centroid variants
    print("\n=== Class-Level Bootstrap (B=1000) vs All 10 Centroids ===", flush=True)
    boot_res = {}
    for tag, mname in [("fixed_g5", "QI-micro|UPGMA"), ("S1_c=2.0", "QI-micro|UPGMA"), ("Dgap_k=4.0", "QI-micro|UPGMA"), ("Dgap_k=8.0", "QI-micro|UPGMA")]:
        dch_p = get_parts(dch_trees_keep[tag][mname])
        boot_res[f"{tag}__{mname}"] = {}
        print(f"\n  Target: {tag} / {mname}", flush=True)
        pvals = []
        rows_b = []
        for cname, cL in sorted(ctrees.items()):
            cp = get_parts(cL)
            rng = np.random.default_rng(0)
            diffs_mean, diffs_l1, diffs_l2 = [], [], []
            t1, d1 = dch_p["L1_3grp"]; _, c1 = cp["L1_3grp"]
            t2, d2 = dch_p["L2_15grp"]; _, c2 = cp["L2_15grp"]
            for _ in range(1000):
                i1 = rng.integers(0, len(t1), len(t1))
                i2 = rng.integers(0, len(t2), len(t2))
                dl1 = nmi(t1[i1], d1[i1]) - nmi(t1[i1], c1[i1])
                dl2 = nmi(t2[i2], d2[i2]) - nmi(t2[i2], c2[i2])
                diffs_l1.append(dl1); diffs_l2.append(dl2); diffs_mean.append(0.5 * (dl1 + dl2))
            dm = np.array(diffs_mean)
            p_two = float(2.0 * min((dm <= 0).mean(), (dm >= 0).mean()))
            p_two = min(1.0, max(p_two, 1.0 / 1001.0))
            rows_b.append((cname, float(dm.mean()), float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5)), p_two, float(np.mean(diffs_l1)), float(np.mean(diffs_l2))))
            pvals.append(p_two)
        # Holm correction over 10 centroid variants
        order = np.argsort(pvals)
        holm = np.zeros(len(pvals))
        mxp = 0.0
        for rank, idx_ in enumerate(order):
            mxp = max(mxp, min(1.0, pvals[idx_] * (len(pvals) - rank)))
            holm[idx_] = mxp
        for idx_, (cname, mu, lo, hi, p_raw, dl1, dl2) in enumerate(rows_b):
            sig = "*" if (holm[idx_] < 0.05 and mu > 0) else ("-" if (holm[idx_] < 0.05 and mu < 0) else "NS")
            boot_res[f"{tag}__{mname}"][cname] = dict(diff=mu, ci=[lo, hi], p_raw=p_raw, p_holm=float(holm[idx_]), sig=sig, dl1=dl1, dl2=dl2)
            print(f"    vs {cname:18s}: diff={mu:+.4f} [{lo:+.4f},{hi:+.4f}] (L1:{dl1:+.4f}, L2:{dl2:+.4f}) p_holm={holm[idx_]:.4f} [{sig}]", flush=True)

    with open(f"{ROOT}/probe3_places365_results.json", "w") as f:
        json.dump(dict(sigmas=sigmas, centroids=cscores, dch=res_dch, boot=boot_res), f, indent=1)
    print("\nPROBE 3 PLACES365 DONE!", flush=True)

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "extract":
        extract(sys.argv[2], int(sys.argv[3]))
    elif mode == "eval":
        evaluate_places(int(sys.argv[2]))
