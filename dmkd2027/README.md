# DCH: code for the DMKD 2027 submission

This folder holds the code behind *Debiased Cache Hierarchy: Mining and Auditing Class Taxonomies from Soft Classifier Outputs*, as submitted to the ECML PKDD 2027 Journal Track (Data Mining and Knowledge Discovery). Every number in the paper was produced by the scripts here, on the hardware listed below.

The rest of the repository is the earlier code version (the AAAI submission). This folder imports two parts of it: `src/` and `scripts/diagnostics/`.

## What is frozen

`frozen_v3/dch_v3/` is the DCH v3 operator used throughout the paper:
- gap rule with κ = 4;
- empty-source switch at 5 %;
- masked reassignment;
- QI-micro null fitted by IPF (tolerance 1e-10, at most 200 iterations);
- row-ℓ2 scaling;
- active-set UPGMA with host inheritance.

It was frozen, together with `PREREGISTRATION.md` and `run_confirmation.py`, before the three confirmation benchmarks (DomainNet, NABirds, DBpedia Classes) were scored. `frozen_v3/FROZEN_V3.sha256` lists the hashes. Every experiment script checks them before and after it runs (`common.frozen_check()`).

```bash
cd frozen_v3 && sha256sum -c FROZEN_V3.sha256
cd ../phaseB/eval3d && sha256sum -c --ignore-missing FROZEN_04c.sha256   # caches it also lists are not shipped
```

Two other hash files cover helper code that was also fixed before use:
- `phaseA2/DCH2_FROZEN.sha256`;
- `phaseB/eval3d/FROZEN_04c.sha256`, the WordNet coarse maps for the 3D sets.

The files under these three hashes are byte-identical to the ones that were run.

## Layout

The folder names mirror the working tree on the machine where the experiments ran. Imports and provenance therefore resolve exactly as they did then.

| Folder | Contents |
|---|---|
| `frozen_v3/` | The frozen operator, the preregistered confirmation script, and `data/` with the feature extractors for DomainNet, NABirds and DBpedia Classes |
| `phaseA2/` | ImageNet-1K evaluation (`imeval.py`: six WordNet/BREEDS references, Class-NMI, Sample-NMI, DP), shared small-set helpers, the ImageNet label file |
| `phaseB/` | Text and image loaders, WOS embedding, the 3D coarse maps and evaluation (`eval3d/`), and the self-contained t-FCW point cloud extractor (`tfcw_standalone/`) |
| `phaseC/`, `phaseD/` | Evaluation helpers; feature extraction for 20 Newsgroups, FGVC-Aircraft and the 3D sets (`feat_*.py`); the linear probe (`e4_probe.py`) |
| `probes_20261206/` | Places365 feature extraction |
| `smoke_02b/work/` | Label and taxonomy files for iNaturalist21, CIFAR-100 and CUB-200 |
| `v3_runs/` | Full-bank runs (ImageNet-1K and iNaturalist21 on 8 GPUs), the exploratory benchmarks, subsampling and probe curves, bank imbalance and 3D sensitivity |
| `v4_controls/` | Controls: external baselines on ImageNet-1K, softened probe + L2H, centroid softmax + DCH, merge audit, timings, tree-level metrics on 14 sets (see its `README.md`) |
| `final_round/` | Final-round experiments (F0, F3, F5–F10); see the table below |
| `third_party/PCFH/` | One split helper and the ImageNet reference files (Artifact/Organism, bird subtree, BREEDS) from `github.com/hawkinglai/PCFH` |
| `artifacts/l2h_turtle.npy` | The L2H-TURTLE linkage compared against in Table 1A |
| `paper_results/` | The result JSON files behind the paper's tables, as produced by `final_round/` and `v4_controls/`; `paper_results/final_round/tables/table6a_rows.py` aggregates the Table 5A rows from them |

## Environment

The runs used Python 3.12.2 with:
- torch 2.9.1+cu129 and torchvision 0.24.1;
- numpy 2.5.3, scipy 1.17.0, scikit-learn 1.8.0, pandas 2.3.3;
- nltk 3.9.2 (WordNet), pyarrow 22.0.0, pillow 12.0.0;
- transformers 5.8.0 (text encoders), timm 0.4.5.

The hardware was 8× RTX 5880 Ada (48 GB).

All features and matrix products are float32, with TF32 and reduced-precision reductions disabled (`common.set_precision()`). Two stored CLIP files are exceptions: those of ImageNet-1K and CIFAR-100 were saved in float16. Their median cosine to a float32 re-extraction is 0.99999 (paper, Appendix D).

## Paths

The scripts read four environment variables. Set them once:

```bash
export DCH_DATA=/path/to/data    # features and labels, layout below
source dmkd2027/env.sh           # sets DCH_WORK, DCH_PCFH_TORCH and DCH_PCFH from the checkout
```

| Variable | Meaning |
|---|---|
| `DCH_WORK` | This folder. The scripts write their outputs below it, and those output folders are git-ignored |
| `DCH_DATA` | The data root. The layout is the `DATA_ROOT` layout of the repository's top-level README: `labels/`, `representations/{dinov2,clipvitL14}/{imagenet,cifar100,cub,inat21}_{train,val}.npy`, and `datasets/` for raw data |
| `DCH_PCFH_TORCH` | The repository root, for `src/` and `scripts/diagnostics/` |
| `DCH_PCFH` | `third_party/PCFH` |

Apart from these roots, every file outside the three hash lists is the code that was run. Its absolute server paths were rewritten mechanically into these variables, and nothing else changed.

Files under the hash lists were not edited. Four of them still contain server paths:
- `frozen_v3/tests/test_frozen_v3.py`;
- `phaseB/coarse_map.py`;
- `phaseB/eval3d/coarse_map_frozen.py`;
- `phaseB/eval3d/eval3d.py`.

`eval3d.py` only adds those paths to `sys.path`, and the other modules are already importable, so it runs as is. The two coarse-map builders and the test expect the original layout; their output, `coarse_maps_FROZEN.json`, is included.

## Features

Large features are not in the repository. Each extractor writes in float32 below `DCH_WORK`:

| Benchmark | Extractor | Output |
|---|---|---|
| ImageNet-1K, CIFAR-100, CUB-200, iNaturalist21 | stored DINOv2 ViT-g/14 and CLIP ViT-L/14 features. `final_round/f0_recipes.py` re-extracts 32 rows per set and identifies the preprocessing that produced them: 224 crop for ImageNet-1K, CIFAR-100 and CUB-200, 518 for iNaturalist21 | `$DCH_DATA/representations/` |
| DomainNet, NABirds, DBpedia Classes | `frozen_v3/data/extract_{domainnet,nabirds,dbpedia}.py` | `frozen_v3/data/<set>/` |
| FGVC-Aircraft, 20 Newsgroups | `phaseD/feat_aircraft.py`, `phaseD/feat_20ng.py` | `phaseD/feat/<set>/` |
| WOS-46985 | `phaseB/wos_embed.py` (BGE-large-en-v1.5, E5-large-v2) | `phaseB/wos/` |
| Places365 | `probes_20261206/probe3_places365.py`, `extract_dino_shard.py`; `final_round/f9_places224.py` is the 224 control | `probes_20261206/places365/` |
| ShapeNet55, ModelNet40 | `phaseB/tfcw_standalone/extract.py` (training-free t-FCW, per-sample std, corrected GeoPCSD neighbor; see its `NOTICE.md`) | `phaseB/tfcw_standalone/feat/` |
| ScanNet200 | `phaseD/feat_3d.py` (same extractor) | `phaseD/feat/scannet200/` |
| Linear probe logits (Table 1B, Figure 2b) | `phaseD/e4_probe.py` | `phaseD/work/e4_<set>_{val,oof}.npy` |

## Paper tables and the scripts that produce them

Section numbers below follow the submitted PDF.

| Paper item | Scripts | Recorded time |
|---|---|---|
| Table 1A: ImageNet-1K vs. 16 baselines | `v3_runs/fast8gpu_imnet_full.py` (DCH, 10 centroids, DP, K=2 max); `v4_controls/gpu_stream.py` then `r_imnet.py` (Mean-Prob, confusion baselines, controlled Sample-NMI); `final_round/f8_holm_sample.py` (one Holm family over the 16 baselines, Sample-NMI intervals) | LOO cache 95.4 s on 8 GPUs; F8 3 min on CPU |
| Table 1A footnote: timings | `v4_controls/timing_cpu.py` (run alone): 0.28 s post-cache tree, 78.6 s for the 10 centroid trees | |
| Table 1B: probability sources | `v4_controls/r2_l2h.py` (softened probe + L2H/DCH, Cache + L2H); `v3_runs/exp2_subsampling_and_probe.py` (validation vs. LOO queries); `v4_controls/r3.py` (Centroid-Softmax + DCH) | |
| Table 2A: ablations | `v3_runs/exp1_exploratory_kappas.py` (κ = 4 ablation rows); `v4_controls/r_imnet.py` (true-label mask) | |
| Table 2B: class proportion shift | `v3_runs/exp3_mismatch_and_3d.py` section 1 (DCH, Global-Prior, Raw); `final_round/f7_shift.py`, `f7b_k10.py` (Mean-Prob, LOO queries, skewed query streams) | F7 4.5 min on 1 GPU |
| Figure 2 | (a) κ curve: `v3_runs/fast8gpu_imnet_full.py`; (b) τ curve: `v3_runs/exp2_subsampling_and_probe.py`, `v4_controls/r2_l2h.py` | |
| Table 3: planted competition | `final_round/f3_probe_inject.py`; `final_round/f3_n10.py` (Wilcoxon on seed means, n = 10, Holm over four methods; writes `F3/F3_n10.json`) | 41 min (ImageNet-1K) on 1 GPU |
| Table 4: merge audit | `v4_controls/r_imnet.py` (ImageNet-1K census, R4); `final_round/f10_dbpedia_audit.py` (DBpedia Classes) | F10 1 min |
| Table 5A: fixed methods on 14 benchmarks | per-set DCH, centroids and ablations from `frozen_v3/run_confirmation.py` (via `v3_runs/driver_confirmation.py`), `v3_runs/exp1_exploratory_kappas.py`, `exp1_inat_full_k4.py`, `fast8gpu_inat_full.py`, `fast8gpu_imnet_full.py`; new rows from `final_round/f12_sets.py` (12 sets), `f_stream.py` with `run_stream.sh` then `f_big.py` (ImageNet-1K, iNaturalist21), `f56_sets.py` (single encoder), `f13_minimal.py` (class-mean kernel + Global-Prior, after `f12_sets.py` and `f_stream.py`); aggregation `paper_results/final_round/tables/table6a_rows.py` | `f12_sets.py` 10 s (ModelNet40) to 16 min (DomainNet) per set; `f_big.py` 11 min (ImageNet-1K), 24 min (iNaturalist21) |
| Table 5B: tree-level metrics | `v4_controls/r5_trees14.py` | |
| Table 6: gap calibration and kernel switch | `v3_runs/exp1_exploratory_kappas.py`, `fast8gpu_inat_full.py`, `exp3_mismatch_and_3d.py` (3D); `v4_controls/r3.py` (true-label mask on iNaturalist21 and ScanNet200) | |
| Appendix D1 recipes, D2, D3, D4, D5 | `final_round/f0_recipes.py`, `f9_places224.py`; `v3_runs/fast8gpu_imnet_full.py` with `final_round/f8_holm_sample.py`; `v4_controls/r3.py`, `r_imnet.py`; `v4_controls/r5_trees14.py`; `final_round/f56_sets.py`, `f_big.py` | |
| Appendix E1-E3: per-benchmark results | E1 and E2 as for the per-set rows of Table 5A; E3 (kappa grid) `v3_runs/exp1_exploratory_kappas.py`, run after freezing | |
| Appendix F1: subsampling | `v3_runs/exp2_subsampling_and_probe.py` | |

`v4_controls/README.md` gives the run order of the control stages (`run_gpu.sh`, `run_rest.sh`, `run_final.sh`). The two full-bank runs need all 8 GPUs; everything else fits on one GPU or runs on CPU.

Example, one benchmark of Table 5A:

```bash
export DCH_DATA=/path/to/data && source dmkd2027/env.sh
cd dmkd2027/final_round && python f12_sets.py 0 20ng    # GPU id, benchmark; writes final_round/F12/20ng.json
```

## Checks done on this release

- `frozen_v3/FROZEN_V3.sha256` passes in full on a fresh clone of this branch. The other two lists also cover files that are not shipped: feature caches, and one sensitivity script under `eval3d/`. Every file they list that is shipped passes (`sha256sum -c --ignore-missing`).
- Every Python file compiles.
- A fresh copy of the folder, set up only through `env.sh`, reran `final_round/f12_sets.py 0 20ng`. It reproduced the stored `F12/20ng.json` in all 109 numeric fields compared (timing fields excluded), including DCH Class-NMI .711.
- Rerunning `paper_results/final_round/tables/table6a_rows.py` regenerated `f5_cells.json` byte for byte.

No other script was rerun from this copy.

Not included:
- `final_round/f0_recipes.py` also reads a feature-audit JSON from the older PCFH repository (`outputs/v16_inat21_feature_reextract_audit/`), which is not part of this folder.
- The planted-shortcut experiment (F4) was cancelled and is not in the paper, so its script is not here.
