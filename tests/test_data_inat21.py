import json

import numpy as np
import pytest

from data import inat21


def test_inat21_load_labels_encodes_string_families_consistently(tmp_path):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    np.save(labels_dir / "inat21_family_train_labels.npy", np.array(["Felidae", "Canidae", "Felidae"]))
    np.save(labels_dir / "inat21_family_val_labels.npy", np.array(["Canidae", "Ursidae"]))

    y_train, y_val = inat21.load_labels(tmp_path)

    assert y_train.dtype == np.int64
    assert y_val.dtype == np.int64
    assert y_train[1] == y_val[0]
    assert len(np.unique(np.concatenate([y_train, y_val]))) == 3


def test_inat21_load_taxonomy_returns_parent_arrays_aligned_to_family_ids(tmp_path):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    np.save(labels_dir / "inat21_family_train_labels.npy", np.array(["Felidae", "Canidae"]))
    np.save(labels_dir / "inat21_family_val_labels.npy", np.array(["Ursidae"]))
    (labels_dir / "inat21_family_taxonomy.json").write_text(
        json.dumps(
            {
                "family_to_levels": {
                    "Canidae": {"order": "Carnivora", "class": "Mammalia", "phylum": "Chordata", "kingdom": "Animalia"},
                    "Felidae": {"order": "Carnivora", "class": "Mammalia", "phylum": "Chordata", "kingdom": "Animalia"},
                    "Ursidae": {"order": "Carnivora", "class": "Mammalia", "phylum": "Chordata", "kingdom": "Animalia"},
                }
            }
        )
    )

    y_train_raw, y_val_raw = inat21.load_family_labels(tmp_path)
    _, _, family_labels = inat21.encode_family_labels(y_train_raw, y_val_raw)
    taxonomy = inat21.load_taxonomy(tmp_path, family_labels)

    assert set(taxonomy) == {"order", "class", "phylum", "kingdom"}
    for parent in taxonomy.values():
        np.testing.assert_array_equal(parent, np.zeros(3, dtype=np.int64))


def test_inat21_load_rep_uses_requested_representation_directory(tmp_path):
    rep_dir = tmp_path / "representations" / "clipvitL14"
    rep_dir.mkdir(parents=True)
    np.save(rep_dir / "inat21_family_train.npy", np.ones((2, 3), dtype=np.float32))
    np.save(rep_dir / "inat21_family_val.npy", np.zeros((1, 3), dtype=np.float32))

    train, val = inat21.load_rep("clipvitL14", tmp_path)

    assert train.shape == (2, 3)
    assert val.shape == (1, 3)


def test_inat21_load_rep_does_not_alias_clip_to_clipvitl14(tmp_path):
    rep_dir = tmp_path / "representations" / "clipvitL14"
    rep_dir.mkdir(parents=True)
    np.save(rep_dir / "inat21_family_train.npy", np.ones((2, 3), dtype=np.float32))
    np.save(rep_dir / "inat21_family_val.npy", np.zeros((1, 3), dtype=np.float32))

    with pytest.raises(FileNotFoundError):
        inat21.load_rep("clip", tmp_path)
