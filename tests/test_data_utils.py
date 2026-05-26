import numpy as np

from data.utils import sample_per_class


def test_sample_per_class_caps_small_classes():
    y = np.array([0, 0, 0, 1])
    idx = sample_per_class(y, n=2, seed=0)

    assert len(idx) == 3
    assert np.sum(y[idx] == 0) == 2
    assert np.sum(y[idx] == 1) == 1


def test_sample_per_class_returns_all_when_n_is_nonpositive():
    y = np.array([2, 2, 3])
    np.testing.assert_array_equal(sample_per_class(y, n=0, seed=0), np.arange(3))


def test_load_labels_by_stems_accepts_label_suffix(tmp_path):
    from data.generic import load_labels_by_stems

    np.save(tmp_path / "inat21_family_train_labels.npy", np.array([1, 2, 2]))
    np.save(tmp_path / "inat21_family_val_labels.npy", np.array([2, 3]))

    y_train, y_val = load_labels_by_stems(tmp_path, ["inat21_family", "inat21"])

    np.testing.assert_array_equal(y_train, np.array([1, 2, 2]))
    np.testing.assert_array_equal(y_val, np.array([2, 3]))


def test_compact_labels_handles_string_labels():
    from data.generic import compact_labels

    y_train, y_val, labels = compact_labels(
        np.array(["zebra", "ant", "zebra"]),
        np.array(["ant", "bird"]),
    )

    assert labels.tolist() == ["ant", "bird", "zebra"]
    np.testing.assert_array_equal(y_train, np.array([2, 0, 2]))
    np.testing.assert_array_equal(y_val, np.array([0, 1]))


def test_encode_taxonomy_levels_returns_parent_arrays():
    from data.generic import encode_taxonomy_levels

    parents = encode_taxonomy_levels(
        np.array(["Felidae", "Canidae", "Ursidae"]),
        {
            "Felidae": {"order": "Carnivora", "class": "Mammalia"},
            "Canidae": {"order": "Carnivora", "class": "Mammalia"},
            "Ursidae": {"order": "Carnivora", "class": "Mammalia"},
        },
        ("order", "class"),
    )

    assert set(parents) == {"order", "class"}
    np.testing.assert_array_equal(parents["order"], np.zeros(3, dtype=np.int64))
    np.testing.assert_array_equal(parents["class"], np.zeros(3, dtype=np.int64))
