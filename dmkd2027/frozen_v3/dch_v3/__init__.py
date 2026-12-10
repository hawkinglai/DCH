"""DCH v3 — Frozen pre-registered implementation (tag: v3-frozen-prereg)."""
from .core import (
    FROZEN_CONFIG,
    row_l2,
    compute_delta_s,
    cache_probs_gpu,
    fuse_probs,
    suffstats,
    ipf_qi,
    compute_residual,
    scale_residual,
    build_active_tree,
    run_dch_v3,
    run_softened_probe_v3,
)
from .baselines import centroid_representations, all_centroid_trees, ablation_trees
from .eval_stats import eval_refs, joint_class_bootstrap, holm_bonferroni
