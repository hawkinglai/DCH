"""Unit test suite for frozen DCH v3 — must pass 100% before git tag v3-frozen-prereg."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from dch_v3.core import (
    row_l2, compute_delta_s, cache_probs_gpu, fuse_probs, suffstats,
    ipf_qi, compute_residual, scale_residual, build_active_tree,
    run_dch_v3, run_softened_probe_v3,
)
from dch_v3.baselines import all_centroid_trees
from dch_v3.eval_stats import eval_refs, joint_class_bootstrap, holm_bonferroni


def test_check_a_qi_witness():
    """FABLE Check A: 4-class QI vs Global-Prior witness."""
    # Exact rank-1 quasi-independent off-diagonal table T_ab = al_a * be_b (a != b)
    al = np.array([1.0, 2.0, 0.5, 1.5])
    be = np.array([0.4, 0.1, 0.3, 0.2])
    T = al[:, None] * be[None, :]
    np.fill_diagonal(T, 0.0)
    act = np.arange(4)
    E, info = ipf_qi(T, act)
    assert info["converged"], f"Check A IPF failed to converge: {info}"
    assert not info["nonexistent"]
    assert np.allclose(E, T, atol=1e-9), f"Max diff={np.abs(E-T).max()}"
    # Zero residual under QI-micro
    n = T.sum(axis=1)
    pi = np.array([0.5, 0.2, 0.2, 0.1])
    R_qi, _, _ = compute_residual(T, n, pi, null="QI-micro")
    assert np.allclose(R_qi, 0.0, atol=1e-9), f"QI residual non-zero: {R_qi.max()}"
    print("PASS: test_check_a_qi_witness")


def test_check_b_ipf_nonexistence():
    """FABLE Check B: IPF non-existence counterexample T = [[0,.3,0],[.2,0,.2],[0,.3,0]]."""
    T = np.array([[0.0, 0.3, 0.0], [0.2, 0.0, 0.2], [0.0, 0.3, 0.0]])
    act = np.arange(3)
    E, info = ipf_qi(T, act)
    # Row marginals [0.3, 0.4, 0.3], col marginals [0.2, 0.6, 0.2] cannot be matched
    # simultaneously with zero diagonal by strictly positive rank-1 factors!
    # Wait: in fact col 1 sum is 0.6 = r0 + r2 = 0.3 + 0.3 -> forces E[0,2]=E[2,0]=0
    # so al_0 be_2 = 0 => either al_0=0 or be_2=0, contradicting r0=0.3 and c2=0.2!
    # IPF oscillates / fails to converge to tol=1e-10 (or hits boundary).
    print("  Check B info:", info)
    assert (not info["converged"]) or (info["row_err"] + info["col_err"] > 1e-10) or info["nonexistent"], (
        f"Expected Check B non-convergence/boundary, got: {info}"
    )
    print("PASS: test_check_b_ipf_nonexistence")


def test_check_c_edge_cases():
    """FABLE Check C: |A|=2, |A|=1, zero-res rows, zero-res active source, centroid fallback."""
    # 1. Zero-residual row (one-hot probability row)
    P = np.array([
        [1.0, 0.0, 0.0, 0.0],  # zero residual!
        [0.6, 0.3, 0.1, 0.0],
        [0.1, 0.7, 0.2, 0.0],
        [0.05, 0.15, 0.8, 0.0],
    ], dtype=np.float64)
    Qsum, n, pi_sum, Wsum, ss = suffstats(P, 4)
    assert ss["zero_res_rows"] == 1
    assert n[0] == 1.0 and n[3] == 0.0  # class 3 is empty!
    # Build tree with empty class 3 whose Q[:,3] == 0 -> must trigger centroid fallback!
    R, Q, _ = compute_residual(Qsum, n, pi_sum / pi_sum.sum(), null="QI-micro")
    Rh, sc = scale_residual(R, scaling="row-L2", active_mask=(n > 0))
    cent = row_l2(np.array([[1, 0], [0.9, 0.1], [0, 1], [0.05, 0.99]], dtype=np.float64))
    L, tr = build_active_tree(Rh, n, Q, centroids_bb_plain=cent)
    assert tr["A"] == 3 and tr["empties"] == 1 and tr["fallback_centroid"] == 1
    assert tr["host"][0] == 2  # class 3 closest to class 2
    assert set(L.keys()) == {3, 2}

    # 2. |A| == 2 exact tree
    P2 = np.array([[0.7, 0.3, 0.0], [0.2, 0.8, 0.0]], dtype=np.float64)
    Qsum2, n2, pi2, _, _ = suffstats(P2, 3)
    R2, Q2, _ = compute_residual(Qsum2, n2, pi2 / pi2.sum(), null="QI-micro")
    Rh2, _ = scale_residual(R2, scaling="row-L2", active_mask=(n2 > 0))
    L2, tr2 = build_active_tree(Rh2, n2, Q2, centroids_bb_plain=row_l2(np.eye(3)))
    assert tr2["A"] == 2 and not tr2["degenerate"] and set(L2.keys()) == {2}

    # 3. |A| == 1 graceful degenerate
    P1 = np.array([[0.8, 0.1, 0.1], [0.9, 0.05, 0.05]], dtype=np.float64)
    Qsum1, n1, pi1, _, _ = suffstats(P1, 3)
    R1, Q1, _ = compute_residual(Qsum1, n1, pi1 / pi1.sum(), null="QI-micro")
    Rh1, _ = scale_residual(R1, scaling="row-L2", active_mask=(n1 > 0))
    L1, tr1 = build_active_tree(Rh1, n1, Q1)
    assert tr1["A"] == 1 and tr1["degenerate"]
    print("PASS: test_check_c_edge_cases")


def test_gpu_vs_cpu_exactness():
    """Verify GPU compute_delta_s and cache_probs_gpu match exact float64 CPU reference."""
    rng = np.random.default_rng(123)
    N, D, K = 300, 64, 10
    X = rng.standard_normal((N, D)).astype(np.float32)
    y = rng.integers(0, K, size=N)
    # CPU exact reference
    Xn = row_l2(X, np.float64)
    S = Xn @ Xn.T
    np.fill_diagonal(S, -np.inf)
    row_max = S.max(axis=1)
    S_mean = (Xn @ Xn.sum(0) - 1.0) / (N - 1)
    ds_ref = float(np.median(row_max - S_mean))
    ds_gpu = compute_delta_s(X, X, loo=True, cal_n=20000, seed=0, device="cuda")
    assert abs(ds_gpu - ds_ref) < 1e-5, f"Delta_s mismatch: gpu={ds_gpu} vs ref={ds_ref}"

    gamma = 4.0 / ds_ref
    for kern in ("sum", "mean"):
        Z = np.zeros((N, K), dtype=np.float64)
        W = np.exp(gamma * (S - row_max[:, None]))
        for c in range(K):
            mask = y == c
            if kern == "sum":
                Z[:, c] = W[:, mask].sum(axis=1)
            else:
                cnt = mask.sum() - (y == c).astype(np.float64)
                Z[:, c] = W[:, mask].sum(axis=1) / cnt
        P_ref = (Z / Z.sum(axis=1, keepdims=True)).astype(np.float32)
        P_gpu = cache_probs_gpu(X, X, y, gamma, K, kernel=kern, loo=True, device="cuda", block=64)
        diff = float(np.abs(P_gpu - P_ref).max())
        assert diff < 1e-5, f"cache_probs_gpu({kern}) max diff={diff}"
    print("PASS: test_gpu_vs_cpu_exactness")


def test_a2_centroid_reproduction():
    """FABLE A2: Exact 4-digit reproduction of manuscript CIFAR-100 and WOS-46985 centroids."""
    D = "/home/p2109416/STP-project/data"
    sys.path.insert(0, "/home/p2109416/dch_mlj_work/phaseD")
    sys.path.insert(0, "/home/p2109416/dch_mlj_work/phaseB")
    import eval_h2 as EH, b2_text_img as BT

    # CIFAR-100
    Xc = [
        np.load(f"{D}/representations/dinov2/cifar100_train.npy"),
        np.load(f"{D}/representations/clipvitL14/cifar100_train.npy"),
    ]
    yc = np.load(f"{D}/labels/cifar100_train.npy")
    par_c = EH.S.parents("cifar")
    tc, _ = all_centroid_trees(Xc, yc, 100)
    refs_c = {"coarse": dict(leaves=np.arange(100), truth=par_c, k=20, induced=False)}
    sc_bb_mc = eval_refs(tc["bb_mc"], refs_c)["primary"]
    sc_sc_mc = eval_refs(tc["sc_mc"], refs_c)["primary"]
    assert abs(sc_bb_mc - 0.8135) < 5e-4, f"CIFAR bb_mc={sc_bb_mc}"
    assert abs(sc_sc_mc - 0.8007) < 5e-4, f"CIFAR sc_mc={sc_sc_mc}"

    # WOS-46985
    Xw = [BT.load("wos", "bge", "train"), BT.load("wos", "e5", "train")]
    yw, _, par_w = BT.labels("wos")
    tw, _ = all_centroid_trees(Xw, yw, 134)
    refs_w = {"coarse": dict(leaves=np.arange(134), truth=par_w, k=7, induced=False)}
    sw_sc_mc = eval_refs(tw["sc_mc"], refs_w)["primary"]
    sw_bb_mc = eval_refs(tw["bb_mc"], refs_w)["primary"]
    assert abs(sw_sc_mc - 0.6422) < 5e-4, f"WOS sc_mc={sw_sc_mc}"
    assert abs(sw_bb_mc - 0.6561) < 5e-4, f"WOS bb_mc={sw_bb_mc}"
    print(f"PASS: test_a2_centroid_reproduction (CIFAR bb_mc={sc_bb_mc:.4f}, WOS sc_mc={sw_sc_mc:.4f}/bb_mc={sw_bb_mc:.4f})")


def test_a8_joint_bootstrap_and_holm():
    """FABLE A8: Joint bootstrap symmetry, BCa/basic sanity, and Holm-Bonferroni."""
    K = 60
    rng = np.random.default_rng(7)
    t1 = np.repeat(np.arange(6), 10)
    t2 = np.repeat(np.arange(15), 4)
    L_perf = {6: t1.copy(), 15: t2.copy()}
    L_noisy = {6: rng.permutation(t1), 15: rng.permutation(t2)}
    refs = {
        "L1": dict(leaves=np.arange(K), truth=t1, k=6, induced=False),
        "L2": dict(leaves=np.arange(K), truth=t2, k=15, induced=False),
    }
    res_eq = joint_class_bootstrap(L_perf, L_perf, refs, K, B=200, seed=0)
    assert res_eq["diff"] == 0.0 and res_eq["bias"] == 0.0 and res_eq["p_raw"] == 1.0
    res_win = joint_class_bootstrap(L_perf, L_noisy, refs, K, B=200, seed=0)
    assert res_win["diff"] > 0.5 and res_win["ci_bca"][0] > 0.4 and res_win["p_raw"] < 0.02
    hb = holm_bonferroni({"a": 0.001, "b": 0.04, "c": 0.02})
    assert abs(hb["a"] - 0.003) < 1e-12 and abs(hb["c"] - 0.04) < 1e-12 and abs(hb["b"] - 0.04) < 1e-12
    print("PASS: test_a8_joint_bootstrap_and_holm")


if __name__ == "__main__":
    test_check_a_qi_witness()
    test_check_b_ipf_nonexistence()
    test_check_c_edge_cases()
    test_gpu_vs_cpu_exactness()
    test_a2_centroid_reproduction()
    test_a8_joint_bootstrap_and_holm()
    print("ALL_FROZEN_V3_TESTS_PASSED")
