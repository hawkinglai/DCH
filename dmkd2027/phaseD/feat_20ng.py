"""RULES_05 A7: 20 Newsgroups (bydate, headers/footers/quotes removed). Usage: feat_20ng.py data | bge GPU | e5 GPU. fp32, 512 tokens, as phaseB/wos_embed.py but without .half()."""
import sys, os, json, time, numpy as np; sys.dont_write_bytecode = True
O = os.path.dirname(os.path.abspath(__file__)) + "/feat/20ng"; os.makedirs(O, exist_ok=True); D = os.environ["DCH_DATA"]; which = sys.argv[1]
if which == "data":
    from sklearn.datasets import fetch_20newsgroups
    out = {}
    for sp, lab in (("train", "train"), ("test", "val")):
        b = fetch_20newsgroups(subset=sp, remove=("headers", "footers", "quotes"), data_home=os.path.dirname(O) + "/sk20ng", download_if_missing=True); y = np.asarray(b.target)
        assert np.array_equal(y, np.load(f"{D}/labels/20newsgroups_{lab}.npy")), "label order differs from data/labels"
        keep = np.array([len(t.strip()) > 0 for t in b.data]); json.dump([t for t, k in zip(b.data, keep) if k], open(f"{O}/{sp}_text.json", "w")); np.save(f"{O}/{sp}_y.npy", y[keep]); np.save(f"{O}/{sp}_keep.npy", keep)
        out[sp] = dict(n=int(len(y)), empty=int((~keep).sum()), empty_per_class=np.bincount(y[~keep], minlength=20).tolist()); out["names"] = list(b.target_names)
    json.dump(out, open(O + "/data.json", "w"), indent=1); print(out); sys.exit()
os.environ["HF_HOME"] = os.environ["DCH_WORK"] + "/phaseB/dl/hf"; os.environ["HF_HUB_OFFLINE"] = "1"
import torch; from sentence_transformers import SentenceTransformer
name = {"bge": "BAAI/bge-large-en-v1.5", "e5": "intfloat/e5-large-v2"}[which]; t = time.time(); m = SentenceTransformer(name, device=f"cuda:{sys.argv[2]}"); m.max_seq_length = 512
for sp in ("train", "test"):
    X = json.load(open(f"{O}/{sp}_text.json")); T = X if which == "bge" else ["passage: " + x for x in X]; f = m.encode(T, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32); assert np.isfinite(f).all(); f /= np.linalg.norm(f, axis=1, keepdims=True); np.save(f"{O}/{which}_{sp}.npy", f); print(name, sp, f.shape, f"{time.time() - t:.0f}s", "pooling", str(m[1])[:100].replace("\n", " "), flush=True)
