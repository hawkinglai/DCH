"""Exploratory completeness #1 across ALL 11 exploratory benchmarks using exact frozen dch_v3:
  - A2-fixed 10 centroid baselines (incl. exact MC_Ward matching centroid_bb.py / seen_all.py)
  - Full Dgap kappa curve: kappa in [2, 3, 4, 6, 8, 10, 16, 24]
  - Frozen kappa=4 ablations (Raw, Raw_rowL2, Global_Prior, Masked_Prior, QI_macro, Unscaled, Log_Lift, Control_WardRh)
  - Joint class-level bootstrap (B=1000, seed=0) with BCa/basic/pct CIs, bias, Holm-10
  - Places365 multi-parent sensitivity & pre-specified L2 QI-micro vs Global-Prior test (FABLE A6, A7, A8)
  - Cross-supercategory merge counts (P1-12) & host-inheritance ablation on empty-source sets (P1-10)
  - 3-dev-set null x scaling matrix (CIFAR-100, CUB-200, iNat21-mpf300; P0-1)
  - ImageNet-1K single-backbone controls (P1-7(iv)) & Table 1 missing metrics (DP6, Sample-NMI, K=2 Max; P2-5)

Usage: python exp1_exploratory_kappas.py [GPU_ID] [SUBSET_CSV]
"""
import sys, os, csv, json, time, collections, numpy as np

FROZEN = os.environ["DCH_WORK"] + "/frozen_v3"
OUT_DIR = os.environ["DCH_WORK"] + "/v3_runs/results/exp1"
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, FROZEN)
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseA2")
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseB")
sys.path.insert(0, os.environ["DCH_WORK"] + "/phaseD")

from dch_v3.core import run_dch_from_P
from dch_v3 import (
    compute_delta_s, cache_probs_gpu, fuse_probs, run_dch_v3,
    all_centroid_trees, ablation_trees, eval_refs, joint_class_bootstrap, holm_bonferroni,
)
from dch_v3.core import suffstats, compute_residual, scale_residual, build_active_tree
from dch_v3.eval_stats import get_ref_predictions
import imeval as I, eval_h2 as EH, b2_text_img as BT
from sklearn.metrics import normalized_mutual_info_score as nmi

D = os.environ["DCH_DATA"]
W2 = os.environ["DCH_WORK"] + "/smoke_02b/work"
F3D = os.environ["DCH_WORK"] + "/phaseB/tfcw_standalone/feat"
E3D = os.environ["DCH_WORK"] + "/phaseB/eval3d"
P365 = os.environ["DCH_WORK"] + "/probes_20261206/places365"

gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
dev = f"cuda:{gpu}"
KAPPAS = [2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 16.0, 24.0]


def cross_supercategory_merges(L, truth_par, leaves):
    """Count merges along the dendrogram whose two merged subtrees contain strictly different coarse supercategories (P1-12)."""
    # Using exact hierarchy cut sequence k = max(L) down to 2
    ks = sorted(L.keys(), reverse=True)
    # Track partition groups on leaves at each step; when two groups merge, check if their coarse-label sets are disjoint
    prev_groups = None
    total_merges = 0
    cross_merges = 0
    early_cross_half = 0
    K_sub = len(leaves)
    for k in ks:
        lab = L[k][leaves]
        g2idx = collections.defaultdict(set)
        for i, g in enumerate(lab):
            g2idx[int(g)].add(i)
        cur_sets = [frozenset(s) for s in g2idx.values()]
        if prev_groups is not None:
            prev_set = set(prev_groups)
            new_groups = [s for s in cur_sets if s not in prev_set]
            for ng in new_groups:
                children = [pg for pg in prev_groups if pg.issubset(ng)]
                if len(children) >= 2:
                    total_merges += len(children) - 1
                    c_sets = [set(int(truth_par[i]) for i in ch) for ch in children]
                    # Check if union has >1 coarse class and children do not all share the same single coarse class
                    all_same_single = all(len(cs) == 1 for cs in c_sets) and len(set().union(*c_sets)) == 1
                    if not all_same_single:
                        cross_merges += len(children) - 1
                        if k > K_sub // 2:
                            early_cross_half += len(children) - 1
        prev_groups = cur_sets
    return dict(total_merges=total_merges, cross_merges=cross_merges, early_cross_top_half=early_cross_half)


def load_places365():
    Xd = np.load(f"{P365}/dinov2_val.npy")
    Xc = np.load(f"{P365}/clip_val.npy")
    y = np.load(f"{P365}/val_y.npy").astype(np.int64)
    # Parse MIT scene_hierarchy.csv
    rows = list(csv.reader(open(f"{P365}/scene_hierarchy.csv")))
    # Header rows: row 0 = L1 names (cols 1..3), row 1 = L2 names (cols 4..19)
    # Inspect exact format matching probe3_places365.py
    l1_lvs, l1_tr = [], []
    l2_lvs, l2_tr = [], []
    l1_first_lvs, l1_first_tr = [], []
    l2_first_lvs, l2_first_tr = [], []
    for idx, r in enumerate(rows[2:]):
        l1_flags = [int(x) for x in r[1:4]]
        l2_flags = [int(x) for x in r[4:20]]
        if sum(l1_flags) == 1:
            l1_lvs.append(idx); l1_tr.append(l1_flags.index(1))
        if sum(l1_flags) >= 1:
            l1_first_lvs.append(idx); l1_first_tr.append(l1_flags.index(1))
        if sum(l2_flags) == 1:
            l2_lvs.append(idx); l2_tr.append(l2_flags.index(1))
        if sum(l2_flags) >= 1:
            l2_first_lvs.append(idx); l2_first_tr.append(l2_flags.index(1))
    # Remap l2_tr to contiguous 0..k2-1
    u2 = sorted(set(l2_tr)); m2 = {v: i for i, v in enumerate(u2)}
    l2_tr = [m2[v] for v in l2_tr]
    u2f = sorted(set(l2_first_tr)); m2f = {v: i for i, v in enumerate(u2f)}
    l2_first_tr = [m2f[v] for v in l2_first_tr]
    refs = {
        "L1_3": dict(leaves=np.array(l1_lvs), truth=np.array(l1_tr), k=len(set(l1_tr)), induced=False),
        "L2_15": dict(leaves=np.array(l2_lvs), truth=np.array(l2_tr), k=len(u2), induced=False),
    }
    sens_refs = {
        "multi_parent_first_L1L2": {
            "L1_3": dict(leaves=np.array(l1_first_lvs), truth=np.array(l1_first_tr), k=len(set(l1_first_tr)), induced=False),
            "L2_16": dict(leaves=np.array(l2_first_lvs), truth=np.array(l2_first_tr), k=len(u2f), induced=False),
        }
    }
    return [Xd, Xc], y, 365, refs, ["L1_3", "L2_15"], sens_refs


def load_dataset(name):
    if name == "cifar100":
        Xs = [np.load(f"{D}/representations/dinov2/cifar100_train.npy"), np.load(f"{D}/representations/clipvitL14/cifar100_train.npy")]
        y = np.load(f"{D}/labels/cifar100_train.npy").astype(np.int64)
        par = EH.S.parents("cifar")
        refs = {"coarse": dict(leaves=np.arange(100), truth=par, k=20, induced=False)}
        return Xs, y, 100, refs, ["coarse"], {}
    if name == "cub200":
        Xs = [np.load(f"{D}/representations/dinov2/cub_train.npy"), np.load(f"{D}/representations/clipvitL14/cub_train.npy")]
        y = np.load(f"{D}/labels/cub_train.npy").astype(np.int64)
        par = EH.S.parents("cub")
        refs = {"coarse": dict(leaves=np.arange(200), truth=par, k=37, induced=False)}
        return Xs, y, 200, refs, ["coarse"], {}
    if name == "aircraft":
        d = EH.dataset("aircraft")
        Xs = [d["X"]["dinov2"][0], d["X"]["clip"][0]]
        y = d["y"].astype(np.int64)
        refs = {}
        for r in ("manufacturer", "family"):
            par = np.asarray(d["refs"][r], dtype=np.int64)
            ok = par >= 0
            refs[r] = dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(par[ok].max() + 1), induced=True)
        return Xs, y, 100, refs, ["manufacturer", "family"], {}
    if name == "wos":
        Xs = [BT.load("wos", "bge", "train"), BT.load("wos", "e5", "train")]
        y, _, par = BT.labels("wos")
        refs = {"coarse": dict(leaves=np.arange(134), truth=par, k=7, induced=False)}
        return Xs, y.astype(np.int64), 134, refs, ["coarse"], {}
    if name == "20ng":
        d = EH.dataset("20ng")
        Xs = [d["X"]["bge"][0], d["X"]["e5"][0]]
        y = d["y"].astype(np.int64)
        par = np.asarray(d["refs"]["subject"], dtype=np.int64)
        ok = par >= 0
        refs = {"subject": dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(par[ok].max() + 1), induced=True)}
        return Xs, y, 20, refs, ["subject"], {}
    if name == "shapenet55":
        X = np.load(f"{F3D}/shapenet55_train.npy")
        y = np.load(f"{F3D}/shapenet55_train_y.npy").astype(np.int64)
        cm = json.load(open(f"{E3D}/coarse_maps_FROZEN.json"))["shapenet55"]
        par = np.array([c["group_index"] for c in cm["classes"]], dtype=np.int64)
        ok = par >= 0
        refs = {"wordnet": dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(len(np.unique(par[ok]))), induced=False)}
        return [X], y, 55, refs, ["wordnet"], {}
    if name == "modelnet40":
        X = np.load(f"{F3D}/modelnet40_train.npy")
        y = np.load(f"{F3D}/modelnet40_train_y.npy").astype(np.int64)
        cm = json.load(open(f"{E3D}/coarse_maps_FROZEN.json"))["modelnet40"]
        par = np.array([c["group_index"] for c in cm["classes"]], dtype=np.int64)
        ok = par >= 0
        refs = {"wordnet": dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(len(np.unique(par[ok]))), induced=False)}
        return [X], y, 40, refs, ["wordnet"], {}
    if name == "scannet200":
        d = EH.dataset("scannet200")
        X = d["X"]["tfcw"][0]
        y = d["y"].astype(np.int64)
        K = d["K"]
        refs = {}
        for r in ("wordnet", "nyu40"):
            par = np.asarray(d["refs"][r], dtype=np.int64)
            ok = par >= 0
            refs[r] = dict(leaves=np.flatnonzero(ok), truth=par[ok], k=int(par[ok].max() + 1), induced=True)
        return [X], y, K, refs, ["wordnet"], {}
    if name == "places365":
        return load_places365()
    if name.startswith("inat21_mpf300_"):
        seed = int(name.split("_")[-1])
        idx = np.load(f"{W2}/inat_idx_mpf300_{seed}.npy")
        yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
        Xd = np.array(np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")[idx], np.float32, copy=True)
        Xc = np.array(np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")[idx], np.float32, copy=True)
        refs = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False)
                for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
        return [Xd, Xc], yt[idx], 1103, refs, ["order", "class", "phylum"], {}
    if name == "inat21_full":
        yt = np.load(f"{W2}/inat_yt.npy").astype(np.int64)
        Xd = np.load(f"{D}/representations/dinov2/inat21_train.npy", mmap_mode="r")
        Xc = np.load(f"{D}/representations/clipvitL14/inat21_train.npy", mmap_mode="r")
        refs = {lv: dict(leaves=np.arange(1103), truth=np.load(f"{W2}/inat_par_{lv}.npy"), k=kk, induced=False)
                for lv, kk in (("order", 273), ("class", 51), ("phylum", 13))}
        return [Xd, Xc], yt, 1103, refs, ["order", "class", "phylum"], {}
    if name == "imagenet1k_full":
        Xd = np.load(f"{D}/representations/dinov2/imagenet_train.npy", mmap_mode="r")
        Xc = np.load(f"{D}/representations/clipvitL14/imagenet_train.npy", mmap_mode="r")
        yt = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")["yt"].astype(np.int64)
        refs = {r: dict(leaves=I.REFS[r][0], truth=I.REFS[r][1], k=k, induced=(r != "artifact_organism")) for r, k in I.KREF.items()}
        pkeys = [r for r in I.KREF if r != "artifact_organism"]
        return [Xd, Xc], yt, 1000, refs, pkeys, {}
    raise ValueError(name)


def run_one(name):
    out_p = f"{OUT_DIR}/{name}.json"
    t0 = time.time()
    print(f"\n================ EXPLORATORY: {name} ================", flush=True)
    Xs, y, K, refs, pkeys, sens_refs = load_dataset(name)
    single_bb = (len(Xs) == 1)

    # 1. All 10 A2-fixed centroid baselines (or 5 if single-backbone)
    ctrees, creps = all_centroid_trees(Xs, y, K)
    cent_names = ["sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls"] if single_bb else list(ctrees.keys())
    cent_scores = {m: eval_refs(ctrees[m], refs, pkeys) for m in cent_names}
    best_cent = max(cent_names, key=lambda m: cent_scores[m]["primary"])

    # 2. Precompute deltas ONCE
    deltas = [compute_delta_s(X, X, loo=True, device=dev) for X in Xs]

    # 3. Full kappa curve
    kappa_curve = {}
    L_k4 = None; P_k4 = None; info_k4 = None
    for kap in KAPPAS:
        L, P_used, info = run_dch_v3(
            Xs, Xs, y, K, kappa=kap, loo=True, device=dev,
            centroids_bb_plain=creps["bb_plain"], precomputed_deltas=deltas,
        )
        ev = eval_refs(L, refs, pkeys)
        kappa_curve[str(kap)] = dict(
            kappa=kap, gammas=info["gammas"], empty_sum_rate=info["empty_sum_rate"],
            kernel_used=info["kernel_used"], A=info["tree"]["A"], empties=info["tree"]["empties"],
            ipf_conv=info["ipf"].get("converged"), score=ev,
        )
        if kap == 4.0:
            L_k4, P_k4, info_k4 = L, P_used, info

    # 3b. Always-P_bar control at kappa=4 (FABLE P1-4: separate switch rule from always P_bar)
    Ps_bar = [cache_probs_gpu(X, X, y, 4.0/d, K, kernel="mean", loo=True, device=dev) for X, d in zip(Xs, deltas)]
    P_bar_k4 = fuse_probs(Ps_bar)
    L_bar_k4, info_bar_k4 = run_dch_from_P(P_bar_k4, K, centroids_bb_plain=creps["bb_plain"])
    always_pbar_k4 = dict(
        score=eval_refs(L_bar_k4, refs, pkeys),
        A=info_bar_k4["tree"]["A"], empties=info_bar_k4["tree"]["empties"],
        raw_score=eval_refs(run_dch_from_P(P_bar_k4, K, null="Raw", scaling="unscaled", centroids_bb_plain=creps["bb_plain"])[0], refs, pkeys),
    )

    # 4. Frozen kappa=4 ablations + joint bootstrap
    abl_trees, _ = ablation_trees(P_k4, K, centroids_bb_plain=creps["bb_plain"])
    abl_scores = {m: eval_refs(abl_trees[m], refs, pkeys) for m in abl_trees}

    boot_cent = {m: joint_class_bootstrap(L_k4, ctrees[m], refs, K, pkeys, B=1000, seed=0) for m in cent_names}
    hb = holm_bonferroni({m: boot_cent[m]["p_raw"] for m in cent_names})
    for m in cent_names:
        boot_cent[m]["p_holm"] = hb[m]
    boot_abl = {m: joint_class_bootstrap(L_k4, abl_trees[m], refs, K, pkeys, B=1000, seed=0)
                for m in ("Global_Prior", "Masked_Prior", "Raw", "Unscaled", "QI_macro", "Log_Lift", "Control_WardRh")}

    # Pre-specified per-ref tests (crucial for Places365 L2 QI vs Global-Prior & ImageNet AO/5ref/6ref!)
    per_ref_boot = {}
    for rk in refs:
        per_ref_boot[rk] = dict(
            vs_best_cent=joint_class_bootstrap(L_k4, ctrees[best_cent], refs, K, [rk], B=1000, seed=0),
            vs_Global_Prior=joint_class_bootstrap(L_k4, abl_trees["Global_Prior"], refs, K, [rk], B=1000, seed=0),
        )

    # Extra diagnostics
    extra = {}
    # Cross-supercategory merges on first primary ref
    r0 = pkeys[0]
    if len(refs[r0]["leaves"]) <= 400:
        extra["cross_merges_dch"] = cross_supercategory_merges(L_k4, refs[r0]["truth"], refs[r0]["leaves"])
        extra["cross_merges_best_cent"] = cross_supercategory_merges(ctrees[best_cent], refs[r0]["truth"], refs[r0]["leaves"])

    # Host-inheritance ablation if empties > 0 (P1-10)
    if info_k4["tree"]["empties"] > 0:
        Qsum, n_eff, pi_sum, _, _ = suffstats(P_k4, K)
        R, Q, _ = compute_residual(Qsum, n_eff, pi_sum / pi_sum.sum(), null="QI-micro")
        Rh, _ = scale_residual(R, scaling="row-L2", active_mask=(n_eff > 0))
        # Compare primary Rh host vs pure centroid host vs active-only evaluation!
        act_mask = n_eff > 0
        # Build active-only refs
        act_refs = {}
        for rk, spec in refs.items():
            keep = act_mask[spec["leaves"]]
            act_refs[rk] = dict(leaves=spec["leaves"][keep], truth=spec["truth"][keep], k=spec["k"], induced=spec.get("induced", False))
        # Pure centroid host attachment
        L_cent_host, tr_ch = build_active_tree(np.where(act_mask[:, None] & act_mask[None, :], Rh, 0.0), n_eff, np.zeros_like(Q), centroids_bb_plain=creps["bb_plain"])
        extra["host_ablation"] = dict(
            empties=info_k4["tree"]["empties"],
            fallback_Q=info_k4["tree"]["fallback_Q"],
            fallback_centroid=info_k4["tree"]["fallback_centroid"],
            dch_all_classes=eval_refs(L_k4, refs, pkeys)["primary"],
            dch_active_only=eval_refs(L_k4, act_refs, pkeys)["primary"],
            dch_centroid_host=eval_refs(L_cent_host, refs, pkeys)["primary"],
        )

    # Sensitivity refs (e.g. Places365 multi-parent first assignment)
    if sens_refs:
        extra["sensitivity"] = {}
        for sname, sref in sens_refs.items():
            sk = list(sref.keys())
            sc_s = {"DCH_v3": eval_refs(L_k4, sref, sk)["primary"]}
            for m in cent_names:
                sc_s[m] = eval_refs(ctrees[m], sref, sk)["primary"]
            extra["sensitivity"][sname] = sc_s

    # Dev 4x4 null x scaling matrix on CIFAR-100, CUB-200, iNat21-mpf300_0 (P0-1)
    if name in ("cifar100", "cub200", "inat21_mpf300_0"):
        mat = {}
        for nl in ("Raw", "Global-Prior", "Masked-Prior", "QI-micro", "QI-macro"):
            mat[nl] = {}
            for sc in ("unscaled", "row-max", "sqrt-peak", "row-L2"):
                Lm, _ = run_dch_from_P(P_k4, K, null=nl, scaling=sc, centroids_bb_plain=creps["bb_plain"])
                mat[nl][sc] = eval_refs(Lm, refs, pkeys)["primary"]
        extra["dev_null_x_scaling_k4"] = mat

    # ImageNet-1K extras: 6-ref bootstrap, single-backbone controls (P1-7(iv)), Table 1 missing cells (P2-5)
    if name == "imagenet1k_full":
        k6 = list(I.KREF.keys())
        extra["imagenet_6ref_scores"] = {
            "DCH_v3": eval_refs(L_k4, refs, k6)["primary"],
            **{m: eval_refs(ctrees[m], refs, k6)["primary"] for m in cent_names},
            **{m: eval_refs(abl_trees[m], refs, k6)["primary"] for m in abl_trees},
        }
        best6 = max(cent_names, key=lambda m: extra["imagenet_6ref_scores"][m])
        extra["imagenet_6ref_boot_vs_best"] = joint_class_bootstrap(L_k4, ctrees[best6], refs, K, k6, B=1000, seed=0)

        # Single-backbone controls (DINOv2 only, CLIP only) at kappa=4 vs 5 single-bb centroids
        sb = {}
        for bname, Xb, db in (("dinov2", Xs[0], deltas[0]), ("clip", Xs[1], deltas[1])):
            ct_b, cr_b = all_centroid_trees([Xb], y, K)
            L_b, _, inf_b = run_dch_v3([Xb], [Xb], y, K, kappa=4.0, loo=True, device=dev, centroids_bb_plain=cr_b["bb_plain"], precomputed_deltas=[db])
            sb[bname] = dict(
                dch_5ref=eval_refs(L_b, refs, pkeys)["primary"],
                dch_6ref=eval_refs(L_b, refs, k6)["primary"],
                dch_AO=eval_refs(L_b, refs, ["artifact_organism"])["primary"],
                centroids_5ref={m: eval_refs(ct_b[m], refs, pkeys)["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
                centroids_6ref={m: eval_refs(ct_b[m], refs, k6)["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
                centroids_AO={m: eval_refs(ct_b[m], refs, ["artifact_organism"])["primary"] for m in ("sc_plain", "sc_mc", "sc_ward", "sc_mc_ward", "sc_csls")},
            )
        extra["single_backbone_controls_k4"] = sb

        # Table 1 missing cells (P2-5): DP6, Sample-NMI (using val50k centroid nearest-class & cache val50k), K=2 Max
        Xd_va = np.load(f"{D}/representations/dinov2/imagenet_val.npy")
        Xc_va = np.load(f"{D}/representations/clipvitL14/imagenet_val.npy")
        yv = np.load(os.environ["DCH_WORK"] + "/phaseA2/work/imnet_labels.npz")["yv"].astype(np.int64)
        from dch_v3.core import row_l2
        Xva_sc = row_l2(np.concatenate([row_l2(Xd_va, np.float32), row_l2(Xc_va, np.float32)], 1), np.float32)
        leaf_sc_plain = (Xva_sc @ creps["sc_plain"].astype(np.float32).T).argmax(1)
        leaf_sc_mc = (Xva_sc @ creps["sc_mc"].astype(np.float32).T).argmax(1)
        # Equal-backbone leaf predictor: average normalized cosine scores
        Xva_d = row_l2(Xd_va, np.float32); Xva_c = row_l2(Xc_va, np.float32)
        Xva_bb = row_l2(np.concatenate([Xva_d, Xva_c], 1), np.float32)
        leaf_bb_plain = (Xva_bb @ creps["bb_plain"].astype(np.float32).T).argmax(1)
        leaf_bb_mc = (Xva_bb @ creps["bb_mc"].astype(np.float32).T).argmax(1)
        # Cache val50k leaf predictor at k=4
        Pva_d = cache_probs_gpu(Xd_va, Xs[0], y, 4.0/deltas[0], K, kernel="sum", loo=False, device=dev)
        Pva_c = cache_probs_gpu(Xc_va, Xs[1], y, 4.0/deltas[1], K, kernel="sum", loo=False, device=dev)
        leaf_dch = fuse_probs([Pva_d, Pva_c]).argmax(1)

        t1_extra = {}
        for mname, L_m, leaf_m in [
            ("DCH_v3_k4", L_k4, leaf_dch),
            ("sc_plain", ctrees["sc_plain"], leaf_sc_plain),
            ("sc_mc", ctrees["sc_mc"], leaf_sc_mc),
            ("sc_ward", ctrees["sc_ward"], leaf_sc_plain),
            ("sc_mc_ward", ctrees["sc_mc_ward"], leaf_sc_mc),
            ("bb_plain", ctrees["bb_plain"], leaf_bb_plain),
            ("bb_mc", ctrees["bb_mc"], leaf_bb_mc),
            ("bb_ward", ctrees["bb_ward"], leaf_bb_plain),
            ("bb_mc_ward", ctrees["bb_mc_ward"], leaf_bb_mc),
        ]:
            ev_full = I.evaluate(L_m, np.ones(K, dtype=bool), leaf_m, yv, dp=True)
            k2_lab = L_m[2]
            k2_max = float(max((k2_lab == g).mean() for g in np.unique(k2_lab)))
            t1_extra[mname] = dict(
                cls6=float(np.mean([ev_full[r]["cls"] for r in k6])),
                cls5=float(np.mean([ev_full[r]["cls"] for r in pkeys])),
                AO=float(ev_full["artifact_organism"]["cls"]),
                smp6=float(np.mean([ev_full[r]["smp"] for r in k6])),
                smp5=float(np.mean([ev_full[r]["smp"] for r in pkeys])),
                dp6=float(np.mean([ev_full[r]["dpA"] for r in k6])),
                dp5=float(np.mean([ev_full[r]["dpA"] for r in pkeys])),
                k2_max=k2_max,
            )
        extra["table1_complete_cells"] = t1_extra

    out = dict(
        benchmark=name, N=int(len(y)), K=int(K), primary_keys=list(pkeys),
        deltas=deltas, best_centroid=best_cent,
        centroids=cent_scores, kappa_curve=kappa_curve,
        ablations_k4=abl_scores,
        bootstrap_k4_vs_centroids=boot_cent,
        bootstrap_k4_vs_ablations=boot_abl,
        bootstrap_k4_per_ref=per_ref_boot,
        always_pbar_k4=always_pbar_k4, extra=extra, seconds=round(time.time() - t0, 2),
    )
    json.dump(out, open(out_p, "w"), indent=2)
    bc = boot_cent[best_cent]
    print(f"DONE {name} ({out["seconds"]}s): DCH(k=4)={kappa_curve["4.0"]["score"]["primary"]:.4f} "
          f"vs best_cent({best_cent})={cent_scores[best_cent]["primary"]:.4f} "
          f"(diff={bc["diff"]:+.4f}, p_holm={bc["p_holm"]:.4f}) | "
          f"kappa_curve={[round(kappa_curve[str(k)]["score"]["primary"], 3) for k in KAPPAS]}", flush=True)


if __name__ == "__main__":
    default_list = [
        "cifar100", "cub200", "aircraft", "wos", "20ng",
        "shapenet55", "modelnet40", "scannet200", "places365",
        "inat21_mpf300_0", "inat21_mpf300_1", "inat21_mpf300_2", "inat21_mpf300_3", "inat21_mpf300_42",
        "inat21_full", "imagenet1k_full",
    ]
    targets = sys.argv[2].split(",") if len(sys.argv) > 2 else default_list
    for nm in targets:
        run_one(nm)
    print("EXP1_COMPLETE", flush=True)
