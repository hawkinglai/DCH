# v4 controls (server_rerun_spec_for_claude.md, run 2026-12-07)

Local copy of the code in `/home/p2109416/dch_mlj_work/v4_controls/` on the 8-GPU server. Deliverables:
`revision_notes/v4_controls_results/` (five JSON files and `SUMMARY_V4_CONTROLS.md`).

The frozen v3 module (`frozen_v3/dch_v3`, `FROZEN_V3.sha256`, checked OK before and after the runs) is imported unchanged.
No feature was re-extracted and no DCH constant changed (kappa=4, Empty threshold 0.05, IPF tol 1e-10, 200 iterations).

| File | Role |
|---|---|
| `common.py` | paths, precision flags (TF32 and reduced-precision reductions off), hardware metadata, ImageNet evaluation (`imeval.evaluate`, the Table 1A call) |
| `gpu_stream.py` | GPU passes: timed Delta_s recomputation, clean and extras LOO passes (ImageNet 8 shards, iNat 6 shards, same blocks as v3), 5-fold OOF cache, 50k validation P |
| `trees.py` | linkage replicas of the frozen tree functions (checked label-equal), DP and Dasgupta sweep (checked equal to `imeval` DP), random trees, Artifact/Organism census |
| `r2_l2h.py` | R2 L2H and DCH on softened probe logits, Cache + L2H |
| `r_imnet.py` | R1, ImageNet R3b, R4, R5.2 |
| `r3.py` | R3a Centroid-Softmax + DCH (exact LOO centroids, brute-force checked), R3b iNat and ScanNet200 |
| `r5_trees14.py` | R5.3 tree metrics on 14 benchmarks |
| `timing_cpu.py` | R5.1 post-cache and centroid CPU timings, run alone at the end |
| `assemble.py` | builds the five deliverable JSON files |
| `summarize.py` | local: prints the Markdown tables from the JSON files |
| `run_gpu.sh`, `run_rest.sh`, `run_final.sh` | drivers, run in that order |

Host note: `nvidia-smi` failed during the run (NVML driver/library version mismatch, kernel module 595.99.02 vs library
595.112.07); CUDA itself worked. Idle GPUs were confirmed with `torch.cuda.mem_get_info` (47.0 of 47.4 GiB free on all 8) and
`fuser /dev/nvidia*` before launch.

Run log (2026-12-07): every stage finished. The `rc=` values in `work/logs/rest.log` and `final.log` are all 0 because
`"$(date -Is) ... rc=$?"` expands `$?` after `date` runs, so completion was checked by grepping the logs for Traceback.
Only the first r3b run failed: the iNaturalist21 sum kernel under predicted top-1 has 79 active classes, and the replica
check in `trees.dch_from_stats` asked for k=100. The check now covers only k <= |A|; r3b was rerun before `assemble.py`.
`assemble.py` was rerun once so the `hardware.precision` block records each job's own precision flags instead of the
assembly process's defaults; no number changed. Results and the summary: `revision_notes/v4_controls_results/`.
