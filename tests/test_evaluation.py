import numpy as np

from evaluations.eval import eval_partition_generic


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
