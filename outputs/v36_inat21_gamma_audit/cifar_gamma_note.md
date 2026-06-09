# CIFAR gamma provenance

- Table 1 DCH coarse values `0.805/0.631` match the legacy gamma=5 held-out result.
- Table 2 DCH coarse values `0.814/0.652/0.713` match gamma=3.
- Table 2 DCH fine values `0.923/0.852/0.921` match gamma=21.
- Therefore Table 2 uses endpoint-specific best gamma rather than one gamma selected per dataset. This should be disclosed or replaced by a single predeclared selection rule.

Recovered best-gamma records:

| endpoint   | estimator   | metric               |   best_gamma |   best_value |
|:-----------|:------------|:---------------------|-------------:|-------------:|
| fine_K100  | DCH         | fine_NMI             |           21 |     0.923266 |
| fine_K100  | DCH         | fine_ARI             |           21 |     0.852095 |
| fine_K100  | DCH         | fine_LP              |           21 |     0.9208   |
| fine_K100  | DCH         | fine_cluster_acc     |           21 |     0.9208   |
| fine_K100  | Log-Lift    | fine_NMI             |           21 |     0.923266 |
| fine_K100  | Log-Lift    | fine_ARI             |           21 |     0.852095 |
| fine_K100  | Log-Lift    | fine_LP              |           21 |     0.9208   |
| fine_K100  | Log-Lift    | fine_cluster_acc     |           21 |     0.9208   |
| coarse_K20 | DCH         | taxonomy_NMI         |            3 |     0.813536 |
| coarse_K20 | DCH         | taxonomy_ARI         |            3 |     0.652401 |
| coarse_K20 | DCH         | taxonomy_LP          |            3 |     0.7614   |
| coarse_K20 | DCH         | taxonomy_cluster_acc |            3 |     0.7126   |
| coarse_K20 | Log-Lift    | taxonomy_NMI         |           21 |     0.809049 |
| coarse_K20 | Log-Lift    | taxonomy_ARI         |           21 |     0.614947 |
| coarse_K20 | Log-Lift    | taxonomy_LP          |           21 |     0.7221   |
| coarse_K20 | Log-Lift    | taxonomy_cluster_acc |           21 |     0.7022   |
