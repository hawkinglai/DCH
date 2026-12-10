"""F10: the Table 4 audit on DBpedia Classes (K=219, L1 = 9 groups). Frozen DCH (run_dch_v3, kappa=4, LOO over the 240,942
training texts, BGE + E5). Census = every DCH merge whose two sides each lie in one L1 group and the groups differ
(pure cross-L1 merges), in merge order. For the 7 earliest: class names per side, residual Rhat (row-l2) and masked
reassignment Q between the sides (mean, max, both directions), LOO top-1 confusion counts both directions, and for the
equal-backbone mean-centered UPGMA and Ward centroid trees the first merge containing both sides (direct merge if that
cluster is exactly the union). Usage: python f10_dbpedia_audit.py GPU
"""
import sys, os, json, time
sys.path.insert(0, os.environ["DCH_WORK"] + "/v4_controls"); sys.path.insert(0, os.environ["DCH_WORK"] + "/final_round")
import numpy as np
from common import *
from trees import *
from f12_sets import load
from dch_v3 import run_dch_v3, all_centroid_trees
from dch_v3.core import suffstats
set_precision()
OUT = f"{W}/final_round/F10"; os.makedirs(OUT, exist_ok=True)
gpu = int(sys.argv[1]); dev = f"cuda:{gpu}"
t0 = time.time(); assert frozen_check()["ok"]
Xs, y, K, refs, pkeys = load("dbpedia"); y = np.asarray(y, np.int64)
meta = json.load(open(f"{FROZEN}/data/dbpedia/meta.json")); names = meta["l3_names"]; l1 = np.load(f"{FROZEN}/data/dbpedia/par_l1.npy"); l1n = meta["l1_names"]
ct, cr = all_centroid_trees(Xs, y, K); CZ = centroid_Zs(cr)
L, P, info = run_dch_v3(Xs, Xs, y, K, kappa=KAPPA, loo=True, device=dev, centroids_bb_plain=cr["bb_plain"])
Qs, n, pis, _, _ = suffstats(P, K); d = dch_from_stats(Qs, n, pis, bb_plain=cr["bb_plain"])
assert all(np.array_equal(d["L"][k], L[k]) for k in L), "replica differs"
act = d["act"]; Z = d["Z"]; Q = d["Q"]; Rh = d["Rh"]; top1 = P.argmax(1); C = conf_matrix(y, top1, K)
nA = len(act); members = {i: [int(act[i])] for i in range(nA)}; census = []
for step in range(len(Z)):
    c1, c2 = int(Z[step, 0]), int(Z[step, 1]); m1, m2 = members[c1], members[c2]; members[nA + step] = m1 + m2
    g1, g2 = set(l1[m1].tolist()), set(l1[m2].tolist())
    if len(g1) == 1 and len(g2) == 1 and g1 != g2:
        census.append((step, m1, m2))
def st(M, A, B):
    ab = M[np.ix_(A, B)]; ba = M[np.ix_(B, A)]; return dict(a_to_b_mean=float(ab.mean()), b_to_a_mean=float(ba.mean()), a_to_b_max=float(ab.max()), b_to_a_max=float(ba.max()))
ab_all = [(a, b) for a in range(K) for b in range(K) if l1[a] != l1[b]]
bg = dict(Rhat_mean=float(np.mean([Rh[a, b] for a, b in ab_all])), Q_mean=float(np.mean([Q[a, b] for a, b in ab_all])), C_mean=float(np.mean([C[a, b] for a, b in ab_all])),
          Rhat_q99=float(np.quantile([Rh[a, b] for a, b in ab_all], 0.99)), n_pairs=len(ab_all))
rows = []
for step, m1, m2 in census[:7]:
    A, B = np.array(m1), np.array(m2); row = dict(rank=step + 1, of=int(len(Z)), height=float(Z[step, 2]), side_a=dict(l1=l1n[int(l1[A[0]])], classes=[names[i] for i in A]),
                                                side_b=dict(l1=l1n[int(l1[B[0]])], classes=[names[i] for i in B]),
                                                Rhat=st(Rh, A, B), Q=st(Q, A, B), C_loo_top1=dict(a_to_b=int(C[np.ix_(A, B)].sum()), b_to_a=int(C[np.ix_(B, A)].sum())))
    for m in ("bb_mc", "bb_mc_ward"):
        li = lca_info(CZ[m], K, np.concatenate([A, B])); row[m] = dict(**li, direct_merge=bool(li["lca_cluster_size"] == len(A) + len(B)))
    rows.append(row)
out = dict(spec=__doc__, kernel=info["kernel_used"], active=int(nA), n_pure_cross_l1_merges=len(census), background_cross_l1=bg, earliest=rows,
           frozen_check_end=frozen_check(), seconds=time.time() - t0)
json.dump(out, open(f"{OUT}/F10_raw.json", "w"), indent=1, default=float); print("DONE", len(census), [(r["rank"], r["side_a"]["classes"][:2], r["side_b"]["classes"][:2], r["bb_mc"]["direct_merge"]) for r in rows], flush=True)
