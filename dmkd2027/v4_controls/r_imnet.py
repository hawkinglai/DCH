"""ImageNet-1K assembly: R1 (Mean-Prob, Confusion-Sim, Confusion-Cache), R3b (true-label mask), R4 (shortcut audit
verification), R5.1 (post-cache and centroid timings), R5.2 (controlled Sample-NMI). CPU only; reads the GPU stage outputs.
Usage: python r_imnet.py
"""
import sys, os, json, time
import numpy as np
from common import *
from trees import *

K = 1000
BBS = ("dinov2", "clipvitL14")
t_start = time.time()
yt, yv = imnet_labels()
N = len(yt)
refs, k6, k5 = imnet_refs()
import imeval as I


def load_shards(d, nsh=8):
    out = {}
    for s in range(nsh):
        z = np.load(f"{WORK}/{d}/shard_{s}of{nsh}.npz")
        for k in z.files:
            if k in ("a", "b"):
                continue
            v = z[k]
            if k.startswith(("Q_", "n_", "pi_", "W_", "zero_res_")):
                out[k] = out.get(k, 0) + v
            else:
                out.setdefault(k, []).append(v)
    for k, v in list(out.items()):
        if isinstance(v, list):
            out[k] = np.concatenate(v)
    return out


# ------------------------------------------------------------------ inputs and reproducibility checks
clean = load_shards("imnet_loo_clean")
ext = load_shards("imnet_loo_extras")
frozen = {}
for s in range(8):
    z = np.load(f"{TMP_IMNET}/shard_{s}of8.npz")
    for a in ("Q", "n", "pi"):
        frozen[a] = frozen.get(a, 0) + z[f"{a}_k_4.0"]
repro = dict(
    max_abs_diff_Q_vs_frozen=float(np.abs(clean["Q_sum_argmax"] - frozen["Q"]).max()),
    max_abs_diff_pi_vs_frozen=float(np.abs(clean["pi_sum_argmax"] - frozen["pi"]).max()),
    n_equal_frozen=bool(np.array_equal(clean["n_sum_argmax"], frozen["n"])),
    max_abs_diff_Q_extras_vs_clean=float(np.abs(ext["Q_sum_argmax"] - clean["Q_sum_argmax"]).max()),
    n_equal_extras_clean=bool(np.array_equal(ext["n_sum_argmax"], clean["n_sum_argmax"])),
)
top1 = ext["top1_sum"].astype(np.int64)
assert len(top1) == N and np.array_equal(np.bincount(top1, minlength=K), clean["n_sum_argmax"].astype(np.int64))
Pval = np.load(f"{WORK}/imnet_val_P_k4.npy")
leaf_cache = Pval.argmax(1)
oof = {}
for s in range(8):
    z = np.load(f"{WORK}/imnet_oof/shard_{s}of8.npz")
    oof.setdefault("idx", []).append(z["idx"]); oof.setdefault("pred", []).append(z["pred"])
oof_pred = np.full(N, -1, np.int64)
oof_pred[np.concatenate(oof["idx"])] = np.concatenate(oof["pred"]).astype(np.int64)
assert (oof_pred >= 0).all()
fid = np.load(f"{WORK}/imnet_fid.npy")

# centroid representations and trees (also R5.1 d timing)
Xs = [np.load(f"{D}/representations/{bb}/imagenet_train.npy", mmap_mode="r") for bb in BBS]
from dch_v3 import all_centroid_trees
cent_times = []
for rep in range(3):
    t = time.time(); ctrees, creps = all_centroid_trees(Xs, yt, K); cent_times.append(time.time() - t)
CZ = centroid_Zs(creps)
for m in ctrees:
    Lz = labels_from_Z(CZ[m], K)
    for k in (2, 13, 30, 100, 300):
        assert np.array_equal(Lz[k], ctrees[m][k]), (m, k)

# DCH and ablations from the clean statistics (R5.1 c timing on the frozen tree)
post_times = []
for rep in range(3):
    t = time.time(); dch = dch_from_stats(clean["Q_sum_argmax"], clean["n_sum_argmax"], clean["pi_sum_argmax"], bb_plain=creps["bb_plain"]); post_times.append(time.time() - t)
L_dch = dch["L"]
abl = {nm: dch_from_stats(clean["Q_sum_argmax"], clean["n_sum_argmax"], clean["pi_sum_argmax"], null=nl, scaling=sc, bb_plain=creps["bb_plain"])
       for nm, nl, sc in (("Raw", "Raw", "unscaled"), ("Global_Prior", "Global-Prior", "row-L2"))}

# validation predictors
from dch_v3.core import row_l2
Xva = [np.load(f"{D}/representations/{bb}/imagenet_val.npy") for bb in BBS]
Xva_bb = row_l2(np.concatenate([row_l2(x, np.float32) for x in Xva], 1), np.float32)
leaf_bb_plain = (Xva_bb @ creps["bb_plain"].astype(np.float32).T).argmax(1)
leaf_bb_mc = (Xva_bb @ creps["bb_mc"].astype(np.float32).T).argmax(1)
Xva_sc = Xva_bb  # identical construction in exp1 (l2 of concatenated per-backbone l2 features)
leaf_sc_plain = (Xva_sc @ creps["sc_plain"].astype(np.float32).T).argmax(1)
leaf_sc_mc = (Xva_sc @ creps["sc_mc"].astype(np.float32).T).argmax(1)
acc = dict(loo_cache_top1=float((top1 == yt).mean()), oof_cache_top1=float((oof_pred == yt).mean()),
           val_cache_top1=float((leaf_cache == yv).mean()), val_bb_plain_top1=float((leaf_bb_plain == yv).mean()),
           val_bb_mc_top1=float((leaf_bb_mc == yv).mean()))

# ------------------------------------------------------------------ R1
W_y = ext["W_y"]
cnt = np.bincount(yt, minlength=K).astype(np.float64)
Mbar = W_y / cnt[:, None]
np.fill_diagonal(Mbar, 0.0)
r1_trees = {}
t = time.time(); Z_mp = sim_upgma_Z(Mbar); r1_trees["Mean-Prob"] = (labels_from_Z(Z_mp, K), time.time() - t)
Mr = Mbar / np.linalg.norm(Mbar, axis=1, keepdims=True)
t = time.time(); Z_mpl2 = sim_upgma_Z(Mr); r1_trees["Mean-Prob (row-l2, diagnostic)"] = (labels_from_Z(Z_mpl2, K), time.time() - t)
C_loo = conf_matrix(yt, top1, K)
t = time.time(); Z_cs = conf_Z(C_loo); r1_trees["Confusion-Sim (LOO cache)"] = (labels_from_Z(Z_cs, K), time.time() - t)
C_oof = conf_matrix(yt, oof_pred, K)
t = time.time(); Z_cc = conf_Z(C_oof); r1_trees["Confusion-Cache (5-fold OOF cache)"] = (labels_from_Z(Z_cc, K), time.time() - t)
r1 = dict(
    spec="R1: external cache and confusion baselines on ImageNet-1K from the frozen kappa=4 fused LOO cache",
    formulas={
        "Mean-Prob": "Mbar_ab = (1/N_a) sum_{i: y_i=a} P_ib (LOO P, no top-1 mask, no debiasing), zero diagonal; S = (Mbar + Mbar^T)/2, off-diagonals / S_max, D = max(1 - S, 0), UPGMA",
        "Mean-Prob (row-l2, diagnostic)": "same with each row of Mbar l2-normalized before symmetrization",
        "Confusion-Sim (LOO cache)": "C_ab = #{i: y_i=a, argmax_c P_ic = b} on the LOO kappa=4 cache; Pc = C / row sums (diagonal included); S = Pc + Pc^T with zero diagonal; then the same S_max rescale and UPGMA (small_main.conf_labels, the formula of the earlier Confusion-Sim/Cache rows)",
        "Confusion-Cache (5-fold OOF cache)": "same formula on out-of-fold kappa=4 cache top-1: the bank of each query is the other four folds (phaseA2/pcfh_split.folds, seed 0, the probe's split), with gamma_l = 4/Delta_s recomputed per fold",
    },
    oof_deltas=json.load(open(f"{WORK}/imnet_oof_deltas.json"))["deltas"], frozen_deltas=json.load(open(f"{TMP_IMNET}/deltas.json"))["deltas"],
    accuracy=acc, reproducibility=repro,
    sample_nmi_predictor="each of these methods' own flat predictor is the kappa=4 cache top-1 on the 50k validation images (the DCH predictor)",
    dp_leaf_set="all 1000 leaves (same call as the Table 1A DP6 cell)",
    methods={},
)
r1["methods"]["DCH"] = dict(eval=imnet_eval(L_dch, leaf_cache, yv), active=int(dch["tree"]["A"]), ipf=dch["ipf"])
for nm, (L, sec) in r1_trees.items():
    rec = dict(eval=imnet_eval(L, leaf_cache, yv), build_seconds=sec)
    rec["boot5"] = boot_vs(L_dch, L, 5)
    rec["boot6"] = boot_vs(L_dch, L, 6)
    r1["methods"][nm] = rec
dump(r1, f"{RES}/r1_imagenet_external_baselines.json")
print("R1 written", time.time() - t_start, flush=True)

# ------------------------------------------------------------------ R3b (ImageNet part)
t = time.time()
tl = dch_from_stats(ext["Q_sum_true"], ext["n_sum_true"], ext["pi_sum_true"], bb_plain=creps["bb_plain"])
r3b_imnet = dict(
    mask="h_i = y_i (true label), sum kernel, kappa=4, same fused LOO P as DCH",
    eval=imnet_eval(tl["L"], leaf_cache, yv), active=int(tl["tree"]["A"]), K=K, ipf=tl["ipf"], zero_residual_rows=int(ext["zero_res_sum_true"]),
    seconds_post_cache=time.time() - t,
    reference_predicted_top1=dict(eval=r1["methods"]["DCH"]["eval"], active=int(dch["tree"]["A"]), ipf=dch["ipf"]),
    boot5_predicted_minus_true=boot_vs(L_dch, tl["L"], 5), boot6_predicted_minus_true=boot_vs(L_dch, tl["L"], 6),
)
dump(r3b_imnet, f"{WORK}/r3b_imagenet.json")
print("R3b ImageNet written", flush=True)

# ------------------------------------------------------------------ R4
meta = np.load(f"{WORK}/im_1000_dch2_tree_meta.npz", allow_pickle=True)
ao = np.array([str(x).lower() for x in meta["art_org_label"]])
names = [str(x) for x in meta["class_names"]]
nid = {nm: i for i, nm in enumerate(names)}
saved = np.load(f"{WORK}/im_1000_dgap_k4_tree.npz", allow_pickle=True)
act = dch["act"]
emp = np.setdiff1d(np.arange(K), act)
host = dch["tree"]["host"]
r4 = dict(spec="R4: verification of the Table 4 census against centroid trees and cache competition evidence",
          dch_Z_equals_saved_audit_tree=bool(np.array_equal(dch["Z"], saved["Z"])), dch_Z_max_abs_diff=float(np.abs(dch["Z"] - saved["Z"]).max()))
cen_audit = {}
for m in ("bb_mc", "bb_mc_ward"):
    cen_audit[m] = ao_census(CZ[m], np.arange(K), np.array([], int), np.array([], int), ao, names)
cen_audit["DCH"] = ao_census(dch["Z"], act, emp, host, ao, names)
r4["census"] = cen_audit
census = cen_audit["DCH"]["pure_art_org_merges"]
# side membership of each DCH census merge (full clusters, all labels)
nA = len(act)
members = {i: [int(act[i])] for i in range(nA)}
sides = {}
for step in range(len(dch["Z"])):
    c1, c2 = int(dch["Z"][step, 0]), int(dch["Z"][step, 1])
    members[nA + step] = members[c1] + members[c2]
    for e in census:
        if e["rank"] == step + 1:
            m1, m2 = members[c1], members[c2]
            a1 = any(ao[x] == "artifact" for x in m1)
            sides[e["rank"]] = (m1, m2) if a1 else (m2, m1)
Q = dch["Q"]; Rh = dch["Rh"]
C_val = conf_matrix(yv, leaf_cache, K)
art_ids = np.flatnonzero(ao == "artifact"); org_ids = np.flatnonzero(ao == "organism")
def pair_stats(M, A_, O_):
    ab = M[np.ix_(A_, O_)]; ba = M[np.ix_(O_, A_)]
    return dict(a_to_b_sum=float(ab.sum()), b_to_a_sum=float(ba.sum()), a_to_b_mean=float(ab.mean()), b_to_a_mean=float(ba.mean()), a_to_b_max=float(ab.max()), b_to_a_max=float(ba.max()))
def background(M):
    ab = M[np.ix_(art_ids, org_ids)]; ba = M[np.ix_(org_ids, art_ids)]
    v = np.concatenate([ab.ravel(), ba.T.ravel()])
    return dict(mean_a_to_b=float(ab.mean()), mean_b_to_a=float(ba.mean()), frac_nonzero_a_to_b=float((ab > 0).mean()), frac_nonzero_b_to_a=float((ba > 0).mean()), q99_either=float(np.quantile(v, 0.99)))
r4["background_all_mapped_artifact_x_organism_pairs"] = dict(n_pairs=int(len(art_ids) * len(org_ids)), Q=background(Q), Rhat=background(Rh), C_loo=background(C_loo), C_val=background(C_val))
pos_in = {m: np.arange(K) for m in ("bb_mc", "bb_mc_ward")}
cut_lab = {m: {k: labels_from_Z(CZ[m], K)[k] for k in (2, 13, 30, 100, 300)} for m in ("bb_mc", "bb_mc_ward")}
rows = []
for e in census:
    A_, O_ = (np.array(s) for s in sides[e["rank"]])
    Am = A_[ao[A_] == "artifact"]; Om = O_[ao[O_] == "organism"]
    row = dict(dch_rank=e["rank"], dch_height=e["height"], art_side_size=int(len(A_)), org_side_size=int(len(O_)),
               art_mapped=[names[i] for i in Am], org_mapped=[names[i] for i in Om])
    for m in ("bb_mc", "bb_mc_ward"):
        info = lca_info(CZ[m], K, np.concatenate([A_, O_]))
        info_m = lca_info(CZ[m], K, np.concatenate([Am, Om]))
        a0, o0 = int(Am[0]), int(Om[0])
        info_pair = lca_info(CZ[m], K, [a0, o0])
        row[m] = dict(lca_full_sides=info, lca_mapped_members=info_m, first_pair=[names[a0], names[o0]], lca_first_pair=info_pair,
                      shared_cluster_first_pair={str(k): bool(cut_lab[m][k][a0] == cut_lab[m][k][o0]) for k in (2, 13, 30, 100, 300)},
                      all_mapped_in_one_cluster={str(k): bool(len(np.unique(cut_lab[m][k][np.concatenate([Am, Om])])) == 1) for k in (2, 13, 30, 100, 300)})
    row["cache_evidence_mapped_members"] = dict(
        Q_masked_reassignment=pair_stats(Q, Am, Om), Rhat_rowl2_residual=pair_stats(Rh, Am, Om),
        C_loo_top1_confusion=pair_stats(C_loo, Am, Om), C_val_top1_confusion=pair_stats(C_val, Am, Om),
        n_loo_images=dict(art=int(cnt[Am].sum()), org=int(cnt[Om].sum())), n_val_images=dict(art=int(np.isin(yv, Am).sum()), org=int(np.isin(yv, Om).sum())))
    if len(Am) * len(Om) <= 12:
        row["per_class_pair"] = [dict(a=names[a], b=names[b], Q_ab=float(Q[a, b]), Q_ba=float(Q[b, a]), Rhat_ab=float(Rh[a, b]), Rhat_ba=float(Rh[b, a]),
                                      C_loo_ab=int(C_loo[a, b]), C_loo_ba=int(C_loo[b, a]), C_val_ab=int(C_val[a, b]), C_val_ba=int(C_val[b, a]))
                                 for a in Am for b in Om]
    rows.append(row)
r4["pairs"] = rows
r4["real_multilabel_check"] = dict(status="not run", reason="ImageNet ReaL annotations (real.json) are not on the server; searched /home/p2109416 and STP-project/data. The spec makes this check conditional on the file existing.")
r4["note"] = "Confusion matrices: rows = true class, columns = predicted class. LOO uses the kappa=4 fused cache over the 1.28M training images; val uses the same cache (bank = all training images) on the 50k validation images."
dump(r4, f"{RES}/r4_audit_verification.json")
print("R4 written", flush=True)

# ------------------------------------------------------------------ R5.1 (CPU parts) and R5.2
r5_cpu = dict(post_cache_seconds_3runs=post_times, centroid_all10_seconds_3runs=cent_times,
              post_cache_scope="QI-micro IPF on the active set + row-l2 + symmetrize/S_max + UPGMA + host inheritance, from the accumulated sufficient statistics",
              centroid_scope="all_centroid_trees: streamed class means of both backbones, the 4 centroid representations and all 10 trees")
L2H_T = I.z_tree(np.load(os.environ["DCH_WORK"] + "/artifacts/l2h_turtle.npy"))
zl = np.load(f"{WORK}/l2h_probe_oof_full_tau1_labels.npz")
L_lp = {int(k): zl[k] for k in zl.files}
C_cen = conf_matrix(yt, np.load(f"{PD}/work/seen/imnet_cen_oof.npy").astype(np.int64), K)
L_confcen = labels_from_Z(conf_Z(C_cen), K)
probe_val = np.load(f"{PD}/work/e4_imagenet_val.npy").argmax(1)
trees12 = [
    ("DCH", L_dch, leaf_cache), ("Centroid (plain, equal-backbone)", ctrees["bb_plain"], leaf_bb_plain),
    ("Centroid (mean-centered, equal-backbone)", ctrees["bb_mc"], leaf_bb_mc), ("Centroid (Ward, sample-concatenated)", ctrees["sc_ward"], leaf_sc_plain),
    ("Centroid (mean-centered Ward, equal-backbone)", ctrees["bb_mc_ward"], leaf_bb_mc), ("Centroid (CSLS, sample-concatenated)", ctrees["sc_csls"], leaf_sc_plain),
    ("Raw (active, unscaled)", abl["Raw"]["L"], leaf_cache), ("Global-Prior (row-l2, active)", abl["Global_Prior"]["L"], leaf_cache),
    ("Mean-Prob", r1_trees["Mean-Prob"][0], leaf_cache), ("Confusion-Centroid (5-fold OOF)", L_confcen, leaf_sc_plain),
    ("L2H-TURTLE", L2H_T, None), ("Linear Probe + L2H", L_lp, probe_val),
]
r52 = dict(predictors=dict(fixed_cache="kappa=4 cache top-1 on the 50k validation images (DCH predictor), accuracy %.5f" % acc["val_cache_top1"],
                           fixed_bb_centroid="nearest equal-backbone plain centroid top-1, accuracy %.5f" % acc["val_bb_plain_top1"],
                           own="each method's own predictor as in Table 1A (L2H-TURTLE: none stored, omitted)"), rows={})
for nm, L, own in trees12:
    e_c = imnet_eval(L, leaf_cache, yv); e_b = imnet_eval(L, leaf_bb_plain, yv)
    r52["rows"][nm] = dict(cls6=e_c["cls6"], cls5=e_c["cls5"], AO=e_c["AO"], dp6=e_c["dp6"], k2_max=e_c["k2_max"],
                           smp5_fixed_cache=e_c["smp5"], smp6_fixed_cache=e_c["smp6"], smp5_fixed_bb_centroid=e_b["smp5"], smp6_fixed_bb_centroid=e_b["smp6"],
                           smp5_own=(imnet_eval(L, own, yv)["smp5"] if own is not None else None))
r5_partial = dict(timing_cpu=r5_cpu, controlled_sample_nmi=r52, hardware=hardware(), frozen_check=frozen_check())
dump(r5_partial, f"{WORK}/r5_imagenet_part.json")
np.savez(f"{WORK}/imnet_trees_for_r5.npz", Z_dch=dch["Z"], act=act, Z_bb_mc=CZ["bb_mc"], Z_bb_mc_ward=CZ["bb_mc_ward"])
print("R5 ImageNet part written", time.time() - t_start, flush=True)
