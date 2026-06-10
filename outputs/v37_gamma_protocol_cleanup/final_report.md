# Unified gamma protocol cleanup

1. Disclose that CIFAR Table 2 uses endpoint-specific best gamma (`3` coarse, `21` fine), while Table 1 uses `gamma=5`; these tables are not a single-gamma comparison.
2. ImageNet: The reconciled selected-gamma table is complete and may replace the legacy main table.
3. Label every main iNaturalist21 long-tail result as the fixed historical `gamma=5` operating point and replace universal-collapse claims with scale-dependent wording.
4. Add `inat21_gamma_robustness_table.tex` to the appendix.
5. Table-8-style DCH row: **keep**. gamma=20 improves 7/16 reported level-metric means; the pattern is mixed, so keep gamma=5.

No main-paper table was updated from seed-0 diagnostics or unreconciled refactor results.
