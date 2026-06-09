# ImageNet gamma and L2H-TURTLE report

- Selection rule: one gamma per dataset, maximizing held-out flat cache leaf accuracy.
- Selected gamma: `20`.
- L2H-TURTLE: seed 0; class-aligned via train-set Hungarian bijection before L2H.
- Maximum gamma=5 NMI difference from the legacy pipeline among recomputed cache methods: `0.434158`.
- Gamma=5 reproduction passes for DCH, Raw, Log-Lift, and Cache-L2H(logP) (maximum rounded-table difference below 0.001).
- Gamma=5 reproduction fails for Cache-L2H(P) (maximum NMI difference 0.141) and Confusion-Cache (maximum NMI difference 0.434). Treat the generated selected-gamma table as diagnostic until those two legacy/refactored implementations are reconciled.
- Column winners:
  - Artifact/Org: DCH (0.889)
  - Entity-13: Log-Lift (0.755)
  - Entity-30: DCH (0.834)
  - Living-17: Centroid Linkage (0.946)
  - Nonliving-26: Log-Lift (0.810)
  - Bird subtree: Log-Lift (0.745)
