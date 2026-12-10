"""Extract fp32 BGE-large-en-v1.5 and E5-large-v2 features for DBpedia Classes (official train split).
Usage:
  python extract_dbpedia.py prep
  python extract_dbpedia.py bge|e5 SHARD_ID NUM_SHARDS GPU_ID
  python extract_dbpedia.py merge
"""
import sys, os, csv, json, time, collections, numpy as np
os.environ["HF_HOME"] = os.environ["DCH_WORK"] + "/phaseB/dl/hf"
os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = os.environ["DCH_WORK"] + "/frozen_v3/data/dbpedia"
cmd = sys.argv[1]

if cmd == "prep":
    rows = list(csv.DictReader(open(f"{ROOT}/DBPEDIA_train.csv", encoding="utf-8")))
    texts = [r["text"] for r in rows]
    assert all(len(t.strip()) > 0 for t in texts), "Empty text found"
    l1_names = sorted(set(r["l1"] for r in rows))
    l2_names = sorted(set(r["l2"] for r in rows))
    l3_names = sorted(set(r["l3"] for r in rows))
    l1_id = {n: i for i, n in enumerate(l1_names)}
    l2_id = {n: i for i, n in enumerate(l2_names)}
    l3_id = {n: i for i, n in enumerate(l3_names)}
    y = np.array([l3_id[r["l3"]] for r in rows], dtype=np.int64)
    l3_to_l2 = collections.defaultdict(set)
    l3_to_l1 = collections.defaultdict(set)
    for r in rows:
        c = l3_id[r["l3"]]
        l3_to_l2[c].add(l2_id[r["l2"]])
        l3_to_l1[c].add(l1_id[r["l1"]])
    assert all(len(v) == 1 for v in l3_to_l2.values())
    assert all(len(v) == 1 for v in l3_to_l1.values())
    par_l1 = np.array([next(iter(l3_to_l1[c])) for c in range(len(l3_names))], dtype=np.int64)
    par_l2 = np.array([next(iter(l3_to_l2[c])) for c in range(len(l3_names))], dtype=np.int64)
    np.save(f"{ROOT}/train_y.npy", y)
    np.save(f"{ROOT}/par_l1.npy", par_l1)
    np.save(f"{ROOT}/par_l2.npy", par_l2)
    json.dump(texts, open(f"{ROOT}/train_texts.json", "w"))
    json.dump(dict(N=len(y), K=len(l3_names), K_l1=len(l1_names), K_l2=len(l2_names),
                   l1_names=l1_names, l2_names=l2_names, l3_names=l3_names),
              open(f"{ROOT}/meta.json", "w"), indent=2)
    print(f"DBPEDIA PREP OK: N={len(y)}, K={len(l3_names)}, L1={len(l1_names)}, L2={len(l2_names)}", flush=True)
elif cmd in ("bge", "e5"):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sid, nsh, gpu = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    texts = json.load(open(f"{ROOT}/train_texts.json"))
    N = len(texts)
    a = (N * sid) // nsh
    b = (N * (sid + 1)) // nsh
    sub = texts[a:b]
    if cmd == "e5":
        sub = ["passage: " + x for x in sub]
    name = {"bge": "BAAI/bge-large-en-v1.5", "e5": "intfloat/e5-large-v2"}[cmd]
    t0 = time.time()
    m = SentenceTransformer(name, device=f"cuda:{gpu}")
    m.max_seq_length = 512
    f = m.encode(sub, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    assert np.isfinite(f).all()
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    np.save(f"{ROOT}/{cmd}_shard_{sid}of{nsh}.npy", f)
    print(f"DONE {cmd} shard {sid}/{nsh} (gpu {gpu}): {f.shape} in {time.time()-t0:.1f}s", flush=True)
elif cmd == "merge":
    nsh = int(sys.argv[2])
    y = np.load(f"{ROOT}/train_y.npy")
    for bb in ("bge", "e5"):
        F = np.concatenate([np.load(f"{ROOT}/{bb}_shard_{s}of{nsh}.npy") for s in range(nsh)], axis=0)
        assert len(F) == len(y) and np.isfinite(F).all()
        np.save(f"{ROOT}/{bb}_train.npy", F.astype(np.float32))
        print(f"MERGED {bb}: {F.shape}", flush=True)
