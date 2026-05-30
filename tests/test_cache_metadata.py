import numpy as np
import torch

import building_hierarchy


def _run_cache_builder(tmp_path, *, gamma=5.0, y_m=None):  #add
    x_q = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    x_m = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    labels = np.asarray([0, 1] if y_m is None else y_m, dtype=np.int64)
    return building_hierarchy.build_cache_probs(
        "train_dino",
        x_q,
        x_m,
        labels,
        dataset_name="toy",
        split="train",
        query_rep="dinov2",
        memory_rep="dinov2",
        query_indices=np.asarray([10, 11], dtype=np.int64),
        memory_indices=np.asarray([10, 11], dtype=np.int64),
        leave_one_out=True,
        cache_dir=tmp_path,
        gamma=gamma,
        block_size=2,
        memory_batch_size=None,
        device="cpu",
        dtype=torch.float32,
        num_classes=2,
    )


def test_cache_metadata_match_reuses_cache(tmp_path, monkeypatch):  #add
    calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        calls["count"] += 1
        return torch.full((2, 2), float(calls["count"]), dtype=torch.float32)

    monkeypatch.setattr(building_hierarchy, "build_sample_memory_cache_probs", fake_builder)

    first = _run_cache_builder(tmp_path)
    second = _run_cache_builder(tmp_path)

    assert calls["count"] == 1
    np.testing.assert_allclose(first.numpy(), second.numpy())
    assert (tmp_path / "train_dino.meta.json").exists()


def test_cache_metadata_gamma_mismatch_recomputes(tmp_path, monkeypatch):  #add
    calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        calls["count"] += 1
        return torch.full((2, 2), float(calls["count"]), dtype=torch.float32)

    monkeypatch.setattr(building_hierarchy, "build_sample_memory_cache_probs", fake_builder)

    first = _run_cache_builder(tmp_path, gamma=5.0)
    second = _run_cache_builder(tmp_path, gamma=6.0)

    assert calls["count"] == 2
    assert not np.array_equal(first.numpy(), second.numpy())


def test_cache_metadata_label_hash_mismatch_recomputes(tmp_path, monkeypatch):  #add
    calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        calls["count"] += 1
        return torch.full((2, 2), float(calls["count"]), dtype=torch.float32)

    monkeypatch.setattr(building_hierarchy, "build_sample_memory_cache_probs", fake_builder)

    first = _run_cache_builder(tmp_path, y_m=[0, 1])
    second = _run_cache_builder(tmp_path, y_m=[1, 0])

    assert calls["count"] == 2
    assert not np.array_equal(first.numpy(), second.numpy())


def test_cache_metadata_missing_meta_recomputes(tmp_path, monkeypatch):  #add
    calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        calls["count"] += 1
        return torch.full((2, 2), float(calls["count"]), dtype=torch.float32)

    monkeypatch.setattr(building_hierarchy, "build_sample_memory_cache_probs", fake_builder)

    first = _run_cache_builder(tmp_path)
    (tmp_path / "train_dino.meta.json").unlink()
    second = _run_cache_builder(tmp_path)

    assert calls["count"] == 2
    assert not np.array_equal(first.numpy(), second.numpy())
