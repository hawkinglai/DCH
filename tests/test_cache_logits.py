import numpy as np
import torch

from models.cache_logits import (
    build_sample_memory_cache_logits,
    build_sample_memory_cache_probs,
    build_sample_memory_cache_probs_gamma_grid,
)


def _l2_normalize_rows(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def _numpy_sample_memory_cache_logits(f_q, f_m, y_m, gamma, k, leave_one_out=False):
    f_q = _l2_normalize_rows(f_q)
    f_m = _l2_normalize_rows(f_m)
    y_m = np.asarray(y_m, dtype=np.int64).reshape(-1)
    affinity = np.exp(-float(gamma) * (1.0 - f_q @ f_m.T))
    if leave_one_out and f_q.shape[0] == f_m.shape[0]:
        diag = np.arange(f_q.shape[0])
        affinity[diag, diag] = 0.0
    logits = np.zeros((f_q.shape[0], k), dtype=np.float64)
    np.add.at(logits, (np.arange(f_q.shape[0])[:, None], y_m.reshape(1, -1)), affinity)
    return logits


def test_sample_memory_cache_logits_match_numpy_reference():
    f_m = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.8, 0.2, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.2, 0.8],
            [0.1, 0.0, 0.9],
        ],
        dtype=np.float64,
    )
    f_q = np.array(
        [
            [1.0, 0.1, 0.0],
            [0.0, 0.9, 0.1],
            [0.2, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    y_m = np.array([0, 0, 1, 2, 2], dtype=np.int64)
    gamma = 5.0

    actual = build_sample_memory_cache_logits(
        f_q, f_m, y_m, gamma=gamma, k=3, block_size=2, device="cpu", dtype=torch.float64
    ).numpy()
    expected = _numpy_sample_memory_cache_logits(f_q, f_m, y_m, gamma, k=3)

    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_sample_memory_cache_probs_are_row_normalized():
    f = np.eye(3, dtype=np.float64)
    y = np.array([0, 1, 2], dtype=np.int64)
    probs = build_sample_memory_cache_probs(f, f, y, gamma=2.0, k=3)
    np.testing.assert_allclose(probs.sum(dim=1).numpy(), np.ones(3), rtol=1e-6, atol=1e-6)


def test_gamma_grid_matches_independent_numpy_references_with_leave_one_out():
    f = np.array(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.2, 0.8]],
        dtype=np.float64,
    )
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    gammas = [1.0, 3.0, 5.0]

    actual = build_sample_memory_cache_probs_gamma_grid(
        f,
        f,
        y,
        gammas,
        k=2,
        block_size=2,
        memory_batch_size=2,
        leave_one_out=True,
        device="cpu",
        dtype=torch.float64,
    )

    for gamma in gammas:
        expected = _numpy_sample_memory_cache_logits(f, f, y, gamma, k=2, leave_one_out=True)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(actual[gamma].numpy(), expected, rtol=1e-6, atol=1e-7)
