import numpy as np

from models.hierarchy import fit_symmetric_score_hierarchy


def test_fit_symmetric_score_hierarchy_keeps_requested_snapshots_and_leaf_layer():
    score = np.array(
        [
            [0.0, 0.9, 0.1, 0.1],
            [0.9, 0.0, 0.1, 0.1],
            [0.1, 0.1, 0.0, 0.8],
            [0.1, 0.1, 0.8, 0.0],
        ],
        dtype=np.float64,
    )

    hierarchy = fit_symmetric_score_hierarchy(score, [2], "unit")

    assert hierarchy.method == "unit"
    assert hierarchy.k_leaf == 4
    assert set(hierarchy.snapshots) == {2, 4}
    assert sorted(tuple(sorted(group)) for group in hierarchy.snapshots[2]) == [(0, 1), (2, 3)]
    assert hierarchy.snapshots[4] == [(0,), (1,), (2,), (3,)]

    assignments = hierarchy.assign_from_leaf(np.array([0, 1, 2, 3]), [2, 4])
    assert assignments.shape == (4, 2)
    assert assignments[0, 0] == assignments[1, 0]
    assert assignments[2, 0] == assignments[3, 0]
