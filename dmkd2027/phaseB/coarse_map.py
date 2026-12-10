"""Deterministic WordNet coarse maps for ShapeNet55 and ModelNet40. Uses label structure only; no features, no predictions.
Rule (fixed before any output was seen): for each class take its WordNet 3.0 noun synset and the shortest hypernym path to entity.n.01 (ties: lexicographically smallest path of synset names).
For depth d, the group of a class is the ancestor at depth d on that path (the class itself if its path is shorter). Choose the d that maximises the number of groups with >=2 classes among depths where those groups cover >=80% of classes; ties -> smaller d. If no depth covers 80%, take the depth with the largest coverage (ties -> smaller d).
Classes in singleton groups are 'orphans': kept as leaves of the tree, excluded from coarse scoring; counted and listed."""
import json, sys, hashlib; from nltk.corpus import wordnet as wn
MODE = sys.argv[1] if len(sys.argv) > 1 else 'shortest'
def path(s): return min((tuple(x.name() for x in p) for p in s.hypernym_paths()), key=lambda p: ((len(p) if MODE == 'shortest' else -len(p)), p))
def build(classes):  # classes: list of (name, synset)
    P = [path(s) for _, s in classes]; tab = {}
    for d in range(1, max(map(len, P))):
        g = [p[d] if len(p) > d else p[-1] for p in P]; cnt = {x: g.count(x) for x in set(g)}; ok = [x for x in cnt if cnt[x] >= 2]; cov = sum(cnt[x] for x in ok) / len(g); tab[d] = (len(ok), cov, g)
    cand = [d for d in tab if tab[d][1] >= 0.8]; best = min(cand, key=lambda d: (-tab[d][0], d)) if cand else min(tab, key=lambda d: (-tab[d][1], d)); g = tab[best][2]; groups = sorted({x for x in g if g.count(x) >= 2})
    return dict(depth=best, per_depth={d: dict(groups_ge2=tab[d][0], coverage=round(tab[d][1], 4)) for d in tab}, groups=groups, num_groups=len(groups), coverage=tab[best][1], classes=[dict(index=i, name=n, synset=s.name(), offset="%08d" % s.offset(), definition=s.definition(), path=list(P[i]), group=g[i], group_index=groups.index(g[i]) if g[i] in groups else -1) for i, (n, s) in enumerate(classes)], orphans=[n for i, (n, _) in enumerate(classes) if g[i] not in groups])
MN = dict(airplane="airplane.n.01", bathtub="bathtub.n.01", bed="bed.n.01", bench="bench.n.01", bookshelf="bookshelf.n.01", bottle="bottle.n.01", bowl="bowl.n.01", car="car.n.01", chair="chair.n.01", cone="cone.n.01", cup="cup.n.01", curtain="curtain.n.01", desk="desk.n.01", door="door.n.01", dresser="chest_of_drawers.n.01", flower_pot="flowerpot.n.01", glass_box="box.n.01", guitar="guitar.n.01", keyboard="computer_keyboard.n.01", lamp="lamp.n.02", laptop="laptop.n.01", mantel="mantel.n.01", monitor="monitor.n.04", night_stand="table.n.02", person="person.n.01", piano="piano.n.01", plant="plant.n.02", radio="radio_receiver.n.01", range_hood="hood.n.06", sink="sink.n.01", sofa="sofa.n.01", stairs="stairway.n.01", stool="stool.n.01", table="table.n.02", tent="tent.n.01", toilet="toilet.n.02", tv_stand="stand.n.04", vase="vase.n.01", wardrobe="wardrobe.n.01")
if __name__ == "__main__":
    import os
    tr = open(os.path.expanduser("~/pointmae_tfcw_gate_v1/Point-MAE/data/ShapeNet55-34/ShapeNet-55/train.txt")).read().split(); ids = sorted({x.split("-")[0] for x in tr}); sn = [(wn.synset_from_pos_and_offset("n", int(i)).lemma_names()[0], wn.synset_from_pos_and_offset("n", int(i))) for i in ids]; out = {"shapenet55": build(sn)}
    names = open("/home/p2109416/STP-project/data/datasets/modelnet40_ply_hdf5_2048/shape_names.txt").read().split(); miss = []
    mn = []
    for n in names:
        try: mn.append((n, wn.synset(MN[n])))
        except Exception as e: miss.append((n, MN.get(n), str(e)[:60]))  # xbox has no WordNet 3.0 noun synset: left out of the map (orphan)
    print("missing", miss)
    assert [m[0] for m in miss] == ["xbox"]; out["modelnet40"] = build(mn); out["modelnet40"]["unmapped"] = ["xbox"]
    for k, v in out.items():
        print("##", k, "classes", len(v["classes"]), "depth", v["depth"], "groups", v["num_groups"], "coverage", round(v["coverage"], 3), "orphans", v["orphans"]); print("  per depth", v["per_depth"])
        for g in v["groups"]: print("   ", g, [c["name"] for c in v["classes"] if c["group"] == g])
    print([ (n, s.name(), s.definition()[:70]) for n, s in mn if n in ("range_hood",)])
    json.dump(out, open(os.path.dirname(os.path.abspath(__file__)) + "/coarse_maps_draft_" + MODE + ".json", "w"), indent=1)
