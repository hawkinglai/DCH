import numpy as np

# from evaluations.eval import eval_partition_generic
from evaluations.eval import eval_partition_generic, eval_partition_taxonomy_levels  #update
from evaluations.metrics import leaf_purity, official_dendrogram_purity, weighted_purity  #add


def test_eval_partition_generic_accepts_taxonomy_labels():
    y_fine = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    y_tax = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 0, 0, 1, 1])

    row = eval_partition_generic(y_fine, pred, k=2, method="unit", taxonomy_eval_labels=y_tax)

    assert row["method"] == "unit"
    assert row["K"] == 2
    assert row["K_effective"] == 2
    assert row["taxonomy_NMI"] == 1.0
    assert row["taxonomy_cluster_acc"] == 1.0
    assert row["fine_LP"] == row["fine_weighted_purity"]
    assert row["taxonomy_LP"] == row["taxonomy_weighted_purity"] == 1.0
    assert np.isnan(row["fine_cluster_acc"])


#new: multi-level taxonomy evaluation should emit one row per taxonomy level.
def test_eval_partition_taxonomy_levels_returns_one_row_per_level():
    y_fine = np.array([0, 1, 2, 3])
    pred = np.array([0, 0, 1, 1])
    taxonomy = {
        "coarse_a": np.array([0, 0, 1, 1]),
        "coarse_b": np.array([0, 1, 0, 1]),
    }

    rows = eval_partition_taxonomy_levels(
        y_fine=y_fine,
        pred=pred,
        k=2,
        method="selected_D1",
        taxonomy_eval_labels_by_level=taxonomy,
    )

    assert [row["taxonomy_level"] for row in rows] == ["coarse_a", "coarse_b"]
    assert [row["K_taxonomy"] for row in rows] == [2, 2]
    assert all("fine_NMI" in row for row in rows)
    assert all("taxonomy_NMI" in row for row in rows)
    assert [row["taxonomy_LP"] for row in rows] == [1.0, 0.5]


def test_leaf_purity_matches_treevae_sample_weighting():
    y_true = np.array([0, 0, 1, 1, 1])
    leaves = np.array([0, 0, 0, 1, 1])

    assert leaf_purity(y_true, leaves) == 0.8
    assert weighted_purity(y_true, leaves) == leaf_purity(y_true, leaves)


def test_official_dendrogram_purity_uses_sample_labels():  #add
    snapshots = {
        1: [(0, 1, 2)],
        2: [(0, 1), (2,)],
        3: [(0,), (1,), (2,)],
    }
    y_true = np.array([0, 0, 1, 1])
    leaf_assign = np.array([0, 1, 2, 2])

    assert official_dendrogram_purity(snapshots, y_true, leaf_assign, 3) == 1.0
