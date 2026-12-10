"""Tree builders that also return the scipy linkage matrix Z, and tree-level metrics computed from label cuts.

Builders replicate the frozen dch_v3 functions step by step (same symmetrization, S_max rescale, distance, linkage); every
caller checks that the labels equal the frozen function's labels before using Z.
"""
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


def labels_from_Z(Z, n):
    return {k: fcluster(Z, t=k, criterion="maxclust") - 1 for k in range(n, 1, -1)}


def sim_upgma_Z(S):
    """baselines._sim_upgma_tree / small_main.sim_labels with the linkage matrix."""
    K = len(S)
    sim = 0.5 * (S + S.T)
    np.fill_diagonal(sim, 1.0)
    off = ~np.eye(K, dtype=bool)
    hi = float(sim[off].max())
    if hi > 1e-12:
        sim = sim / hi
        np.fill_diagonal(sim, 1.0)
    d = np.maximum(1.0 - sim, 0.0)
    np.fill_diagonal(d, 0.0)
    return linkage(squareform(d, checks=False), method="average")


def csls_Z(C):
    K = len(C)
    Sm = C @ C.T
    kk = min(10, K - 1)
    r = np.sort(np.where(np.eye(K, dtype=bool), -9.0, Sm), axis=1)[:, -kk:].mean(axis=1)
    return sim_upgma_Z(2.0 * Sm - r[:, None] - r[None, :])


def centroid_Zs(reps):
    return dict(
        sc_plain=sim_upgma_Z(reps["sc_plain"] @ reps["sc_plain"].T), sc_mc=sim_upgma_Z(reps["sc_mc"] @ reps["sc_mc"].T),
        sc_ward=linkage(reps["sc_plain"], method="ward"), sc_mc_ward=linkage(reps["sc_mc"], method="ward"),
        sc_csls=csls_Z(reps["sc_plain"]),
        bb_plain=sim_upgma_Z(reps["bb_plain"] @ reps["bb_plain"].T), bb_mc=sim_upgma_Z(reps["bb_mc"] @ reps["bb_mc"].T),
        bb_ward=linkage(reps["bb_plain"], method="ward"), bb_mc_ward=linkage(reps["bb_mc"], method="ward"),
        bb_csls=csls_Z(reps["bb_plain"]),
    )


def conf_matrix(y, pred, K):
    C = np.zeros((K, K))
    np.add.at(C, (np.asarray(y), np.asarray(pred)), 1.0)
    return C


def conf_Z(C):
    """small_main.conf_labels: row-normalize the confusion counts, S = Pc + Pc^T with zero diagonal, average linkage."""
    r = C.sum(1, keepdims=True).astype(float)
    r[r == 0] = 1
    Pc = C / r
    S = Pc + Pc.T
    np.fill_diagonal(S, 0)
    return sim_upgma_Z(S)


def dch_from_stats(Qsum, n, pi_sum, null="QI-micro", scaling="row-L2", bb_plain=None):
    """tree_from_stats of the v3 full-bank scripts, plus the active-set linkage matrix (average branch)."""
    from dch_v3.core import compute_residual, scale_residual, build_active_tree
    pi = pi_sum / pi_sum.sum()
    R, Q, ipf = compute_residual(Qsum, n, pi, null=null)
    Rh, sc = scale_residual(R, scaling=scaling, active_mask=(n > 0))
    L, tr = build_active_tree(Rh, n, Q, centroids_bb_plain=bb_plain, linkage_method="average")
    act = np.flatnonzero(n > 0)
    A = len(act)
    Ra = Rh[np.ix_(act, act)]
    S = 0.5 * (Ra + Ra.T)
    np.fill_diagonal(S, 1.0)
    off = ~np.eye(A, dtype=bool)
    hi = float(S[off].max())
    if hi > 1e-12:
        S = S / hi
        np.fill_diagonal(S, 1.0)
    d = np.maximum(1.0 - S, 0.0)
    np.fill_diagonal(d, 0.0)
    Z = linkage(squareform(d, checks=False), method="average")
    La = labels_from_Z(Z, A)
    for k in sorted({k for k in (2, 13, 30, 100, 300, A) if 2 <= k <= A}):  # A can be < 100 (hub-collapsed sum kernel)
        assert np.array_equal(La[k], L[k][act]), f"linkage replica differs from build_active_tree at k={k}"
    return dict(L=L, Z=Z, act=act, Q=Q, R=R, Rh=Rh, ipf=ipf, tree=tr, S_max=hi)


def full_K_labels_from_Z(Z, n_leaves):
    return labels_from_Z(Z, n_leaves)


def random_tree_labels(K, seed):
    """Uniform random agglomeration: at every step merge two clusters drawn uniformly without replacement."""
    rng = np.random.default_rng(seed)
    lab = np.arange(K)
    clusters = [[i] for i in range(K)]
    L = {K: lab.copy()}
    while len(clusters) > 2:
        i, j = sorted(rng.choice(len(clusters), size=2, replace=False))
        clusters[i] = clusters[i] + clusters[j]
        del clusters[j]
        v = np.empty(K, dtype=np.int64)
        for g, c in enumerate(clusters):
            v[c] = g
        L[len(clusters)] = v
    return L


def sweep_metrics(L, leaves, truth):
    """Dendrogram Purity and Dasgupta cost from the nested label cuts L (keys n..2) restricted to `leaves`.

    DP follows imeval.evaluate: pairs first joined at level k contribute the share of their cluster's restricted leaves
    that carry their reference group; pairs joined only at the root contribute 0 (imeval convention, `dp`), and
    `dp_root` adds the root level (Kobren et al.). Dasgupta cost uses w_ab = 1{g(a)=g(b)} and counts the restricted
    size of the lowest common cluster, with the root included. The oracle (each reference group a subtree) costs
    sum_g (m_g^3 - m_g)/3, which every binary tree attains on a unit-weight clique.
    """
    leaves = np.asarray(leaves, dtype=np.int64)
    _, t = np.unique(np.asarray(truth), return_inverse=True)
    G = int(t.max()) + 1
    m = len(leaves)
    ks = sorted(L.keys(), reverse=True)
    prev = None
    dp_sum = 0.0
    das = 0.0
    total_same = float(sum(c * (c - 1) / 2 for c in np.bincount(t, minlength=G)))
    joined_same = 0.0
    for k in ks + [1]:
        lab = np.zeros(m, dtype=np.int64) if k == 1 else np.unique(L[k][leaves], return_inverse=True)[1]
        if prev is None:
            # level n: clusters may already hold several leaves (e.g. inherited classes share their host's label)
            cnt = np.zeros((lab.max() + 1, G)); np.add.at(cnt, (lab, t), 1.0)
            size = cnt.sum(1)
            same_pairs = (cnt * (cnt - 1) / 2).sum(1)
            for c in np.flatnonzero(same_pairs > 0):
                dp_sum += float(((cnt[c] * (cnt[c] - 1) / 2) * (cnt[c] / size[c])).sum())
                das += float(size[c] * same_pairs[c])
                joined_same += float(same_pairs[c])
            prev = lab
            prev_cnt = cnt
            continue
        if np.array_equal(lab, prev):
            continue
        cnt = np.zeros((lab.max() + 1, G)); np.add.at(cnt, (lab, t), 1.0)
        pair = np.unique(np.stack([prev, lab], 1), axis=0)
        children = {}
        for o, nn in pair:
            children.setdefault(int(nn), []).append(int(o))
        for nn, olds in children.items():
            if len(olds) < 2:
                continue
            tot = cnt[nn]
            within_old = sum((prev_cnt[o] * (prev_cnt[o] - 1) / 2) for o in olds)
            cross = tot * (tot - 1) / 2 - within_old
            sz = float(tot.sum())
            if k > 1:
                dp_sum += float((cross * (tot / sz)).sum())
            else:
                dp_root_extra = float((cross * (tot / sz)).sum())
            das += sz * float(cross.sum())
            joined_same += float(cross.sum())
        prev = lab
        prev_cnt = cnt
    if "dp_root_extra" not in locals():
        dp_root_extra = 0.0
    assert abs(joined_same - total_same) < 1e-6
    msz = np.bincount(t, minlength=G).astype(float)
    oracle = float(((msz ** 3 - msz) / 3.0).sum())
    return dict(dp=dp_sum / total_same if total_same else float("nan"),
                dp_root=(dp_sum + dp_root_extra) / total_same if total_same else float("nan"),
                dasgupta=das, dasgupta_oracle=oracle, n_leaves=m, same_group_pairs=total_same)


def ao_census(Z, act_ids, inact_ids, hosts, ao, names, cuts=(2, 13, 30, 100, 300)):
    """The census of audit_imagenet_k4_shortcuts.py applied to any linkage over the active ids (centroid trees: all 1000)."""
    from sklearn.metrics import normalized_mutual_info_score as nmi
    nA = len(act_ids)
    def full(Kcut):
        c_act = fcluster(Z, t=Kcut, criterion="maxclust")
        c = np.zeros(len(ao), dtype=int)
        c[act_ids] = c_act
        for cid, hid in zip(inact_ids, hosts):
            c[cid] = c[hid]
        return c
    cl2 = full(2)
    b_art = 1 if np.sum((cl2 == 1) & (ao == "artifact")) > np.sum((cl2 == 2) & (ao == "artifact")) else 2
    b_org = 3 - b_art
    mapped = (ao == "artifact") | (ao == "organism")
    ab = np.flatnonzero(cl2 == b_art); ob = np.flatnonzero(cl2 == b_org)
    out = dict(active_classes=nA, total_merges=int(len(Z)), mapped_classes=int(mapped.sum()),
               k2_artifact_organism_nmi=float(nmi(ao[mapped], cl2[mapped])),
               k2_sizes=[int(len(ab)), int(len(ob))],
               k2_artifact_branch=dict(total=int(len(ab)), artifact=int((ao[ab] == "artifact").sum()), organism=int((ao[ab] == "organism").sum()), other=int((ao[ab] == "other").sum())),
               k2_organism_branch=dict(total=int(len(ob)), organism=int((ao[ob] == "organism").sum()), artifact=int((ao[ob] == "artifact").sum()), other=int((ao[ob] == "other").sum())))
    out["k2_agreement_count"] = out["k2_artifact_branch"]["artifact"] + out["k2_organism_branch"]["organism"]
    out["k2_agreement_frac"] = out["k2_agreement_count"] / out["mapped_classes"]
    members = {i: [int(act_ids[i])] for i in range(nA)}
    merges = []
    for step in range(len(Z)):
        c1, c2, h = int(Z[step, 0]), int(Z[step, 1]), float(Z[step, 2])
        m1, m2 = members[c1], members[c2]
        members[nA + step] = m1 + m2
        a1 = any(ao[x] == "artifact" for x in m1); o1 = any(ao[x] == "organism" for x in m1)
        a2 = any(ao[x] == "artifact" for x in m2); o2 = any(ao[x] == "organism" for x in m2)
        if (a1 and not o1 and o2 and not a2) or (o1 and not a1 and a2 and not o2):
            ma, mo = (m1, m2) if a1 else (m2, m1)
            merges.append(dict(rank=step + 1, of=int(len(Z)), height=h, art_cluster_size=len(ma), org_cluster_size=len(mo),
                               art_mapped=[names[x] for x in ma if ao[x] == "artifact"], org_mapped=[names[x] for x in mo if ao[x] == "organism"]))
    out["pure_art_org_merge_count"] = len(merges)
    out["pure_art_org_merges"] = merges
    return out


def lca_info(Z, n_leaves, leaf_pos_sets, cuts=(2, 13, 30, 100, 300)):
    """For a set of leaf positions (union of two sides), the first merge whose cluster contains all of them."""
    target = set(int(x) for x in leaf_pos_sets)
    members = {i: {i} for i in range(n_leaves)}
    res = None
    for step in range(len(Z)):
        c1, c2 = int(Z[step, 0]), int(Z[step, 1])
        s = members.pop(c1) | members.pop(c2)
        members[n_leaves + step] = s
        if target <= s:
            res = dict(lca_rank=step + 1, of=int(len(Z)), lca_height=float(Z[step, 2]), lca_cluster_size=len(s))
            break
    return res
