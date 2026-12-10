"""Frozen coarse maps (user decision 2026-12-02): WordNet 3.0 LONGEST hypernym path (ties: lexicographically smallest), group = ancestor at fixed depth 6 (the class itself if its path is shorter), groups need >= 2 classes.
Other classes are orphans: they stay leaves of every tree, but are excluded from coarse scoring. Labels structure only; no features, no predictions. Reuses path() and the ModelNet40 name->synset table of coarse_map.py."""
import json, os, sys, hashlib; sys.argv = [sys.argv[0], "longest"]; sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, H + "/.."); from coarse_map import path, MN, wn; import coarse_map as C; assert C.MODE == "longest"
D = 6; SN = os.path.expanduser("~/pointmae_tfcw_gate_v1/Point-MAE/data/ShapeNet55-34/ShapeNet-55"); rd = lambda s: {x.split("-")[0] for x in open(f"{SN}/{s}.txt").read().split()}
ids = sorted(rd("train") | rd("test")); assert ids == sorted(rd("train")) and len(ids) == 55
names = open("/home/p2109416/STP-project/data/datasets/modelnet40_ply_hdf5_2048/shape_names.txt").read().split(); assert len(names) == 40
def build(cl):  # (name, synset or None), in label-index order
    g = [None if s is None else (lambda p: p[D] if len(p) > D else p[-1])(path(s)) for _, s in cl]; G = sorted({x for x in g if x and g.count(x) >= 2})
    return dict(rule="longest path, depth 6, size>=2", K=len(cl), num_groups=len(G), scored=sum(x in G for x in g), groups={x: [n for (n, _), h in zip(cl, g) if h == x] for x in G}, orphans=[n for (n, _), h in zip(cl, g) if h not in G], classes=[dict(index=i, name=n, synset=s.name() if s else None, group=h if h in G else None, group_index=G.index(h) if h in G else -1) for i, ((n, s), h) in enumerate(zip(cl, g))])
out = dict(shapenet55=build([(lambda s: (s.lemma_names()[0], s))(wn.synset_from_pos_and_offset("n", int(i))) for i in ids]), modelnet40=build([(n, None if n == "xbox" else wn.synset(MN[n])) for n in names]))
assert (out["shapenet55"]["num_groups"], out["shapenet55"]["scored"], out["modelnet40"]["num_groups"], out["modelnet40"]["scored"]) == (6, 51, 6, 30)
f = H + "/coarse_maps_FROZEN.json"; json.dump(out, open(f, "w"), indent=1, sort_keys=True); print(hashlib.sha256(open(f, "rb").read()).hexdigest())
for k, v in out.items(): print(k, v["num_groups"], v["scored"], v["groups"], "ORPHANS", v["orphans"])
