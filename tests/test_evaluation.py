import numpy as np

# from evaluations.eval import eval_partition_generic
from evaluations.eval import eval_partition_generic, eval_partition_taxonomy_levels  #update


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
