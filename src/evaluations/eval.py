import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
try:
    from .metrics import weighted_purity, clustering_acc_hungarian
except ImportError:
    from metrics import weighted_purity, clustering_acc_hungarian


def eval_partition_generic(y_fine: np.ndarray, pred: np.ndarray, k, method, taxonomy_eval_labels=None, side='val'):
    y_fine, pred = np.asarray(y_fine, dtype=np.int64).reshape(-1), np.asarray(pred, dtype=np.int64).reshape(-1)
    row = {
        "method": method,
        "side": "eval",
        "K": int(k),
        "K_effective": int(len(np.unique(pred))),
        "fine_NMI": float(normalized_mutual_info_score(y_fine, pred)),
        "fine_ARI": float(adjusted_rand_score(y_fine, pred)),
        "fine_weighted_purity": weighted_purity(y_fine, pred),
        "fine_cluster_acc": clustering_acc_hungarian(y_fine, pred) if int(k) == int(len(np.unique(y_fine))) else np.nan,
    }
    if taxonomy_eval_labels is None:
        row.update(
            {
                "taxonomy_NMI": np.nan,
                "taxonomy_ARI": np.nan,
                "taxonomy_weighted_purity": np.nan,
                "taxonomy_cluster_acc": np.nan,
            }
        )
        return row
    y_tax = np.asarray(taxonomy_eval_labels, dtype=np.int64).reshape(-1)
    n_tax = int(len(np.unique(y_tax)))
    row.update(
        {
            "taxonomy_NMI": float(normalized_mutual_info_score(y_tax, pred)),
            "taxonomy_ARI": float(adjusted_rand_score(y_tax, pred)),
            "taxonomy_weighted_purity": weighted_purity(y_tax, pred),
            "taxonomy_cluster_acc": clustering_acc_hungarian(y_tax, pred) if int(k) == n_tax else np.nan,
        }
    )
    return row