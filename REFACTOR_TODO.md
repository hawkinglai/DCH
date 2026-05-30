# Torch PCFH Refactor TODO

This file tracks the open-source baseline refactor state. Keep it updated when
an item is completed so future agents can resume without relying on chat
context.

## Current Status

- Core selected_D1 torch path is runnable.
- CIFAR-100 and ImageNet fine-label metrics have been checked against the old code path.
- ImageNet full selected_D1 fine metrics match the old `v14_external_wordnet_fixed_results.csv` on overlapping cuts.
- iNat21 data on the server is family-level: 1103 family leaves, with taxonomy levels `order`, `class`, `phylum`, and `kingdom`.
- Source `v28_source_row_construction_ablation` latest remote commit is output/report-only. Its result is diagnostic: source-row variants remove iNat21 full zero-row collapse but are not main-method replacements.
# - Latest local test result after adding the iNat21 adapter: `12 passed`.
- Latest local test result after ImageNet WordNet generator and script visibility work: `23 passed`. #update

## TODOs

### 1. iNat21 Taxonomy Adapter

# Status: **partially done**
Status: **done** #update

Done:

- Added `src/data/inat21.py`.
- Loads `inat21_family_train_labels.npy` and `inat21_family_val_labels.npy` as string family labels.
- Encodes family strings into stable `int64` family ids.
- Loads `inat21_family_taxonomy.json`.
- Builds parent arrays for `order`, `class`, `phylum`, and `kingdom`.
- Loads iNat21 representations from `representations/<rep>/inat21_{train,val}.npy`; CLIP should be `clipvitL14`.
- Updated `src/data/registry.py` so `inat21` uses this adapter.
- Changed default iNat21 `k_grid` to taxonomy-aligned cuts: `3, 13, 51, 273, 1103`.
- Added `tests/test_data_inat21.py`.

# Still needed:

- After the generic multi-level taxonomy contract exists, wire `building_hierarchy.py` / dataset registry to call `inat21.load_taxonomy()`. Done. #update
- Emit one row per taxonomy level (`order`, `class`, `phylum`, `kingdom`), matching the old iNat21 scripts. Done. #update
- Do not port v28 `label_source` / `hybrid_zero_backoff` source-row variants into the main torch baseline path; keep them as diagnostic appendix material unless explicitly requested.

### 2. ImageNet WordNet Taxonomy Adapter

# Status: **not started**
Status: **done** #update

Problem:

- ImageNet selected_D1 fine metrics match the old code, but `taxonomy_*` columns are `NaN`.
- The torch dataset adapter does not yet expose WordNet taxonomy.

# Needed:

- Port or reuse the old ImageNet WordNet taxonomy generation/loading logic. Done. #update
- Add ImageNet parent mapping to the dataset adapter. Done. #update
- Compare against old `v14_external_wordnet_fixed_results.csv`. Smoke and data consistency verified on server; full comparison remains a separate long run. #update

### 3. Representation Path Cleanup

Status: **done for CLIP aliases**

Decision:

- No CLIP representation aliases. Use `clipvitL14` as the directory name.
- Do not accept `clip` or `clip_nouse` as implicit substitutes; move or symlink data deliberately outside the code if needed.

Still needed:

- Keep data layout strict: labels under `DATA_ROOT/labels`, features under `DATA_ROOT/representations/<rep>`.

### 4. Experiment Script Mode Visibility

# Status: **not started**
Status: **done** #update

Problem:

- Users can confuse smoke mode and full mode.
- Example: ImageNet without `FULL=1` runs `20 * 1000 = 20000` train samples.

# Needed:

- Make `exps/cifar.sh`, `exps/imagenet.sh`, and `exps/inat21.sh` print: Done. #update
  - mode: `smoke` or `full`
  - `PER_CLASS_TRAIN`
  - `PER_CLASS_VAL`
  - expected sample count if known
- README should explicitly say `FULL=1` is required for full data.

### 5. Multi-Taxonomy Evaluation

# Status: **not started**
Status: **done** #update

Problem:

- `eval_partition_generic()` currently accepts only one taxonomy label array.
- CIFAR-100 works because it has one coarse taxonomy.
- iNat21 and ImageNet need multiple taxonomy levels.
- `DatasetSpec.leaf_parent` currently models only one taxonomy parent array, so it cannot represent iNat21's four levels or ImageNet WordNet levels cleanly.

# Needed:

- Add a dataset taxonomy API that can expose zero, one, or many named levels. Done. #update
- Add a generic multi-level taxonomy evaluation helper. Done. #update
- Recommended format: one output row per taxonomy level, with columns like:
  - `taxonomy_level`
  - `K_taxonomy`
  - `taxonomy_NMI`
  - `taxonomy_ARI`
  - `taxonomy_weighted_purity`
  - `taxonomy_cluster_acc`
  - `taxonomy_DP`

### 6. Baseline Method Registry

Status: **not started**

Problem:

- Torch open-source entry currently focuses on selected_D1.
- Old scripts also include:
  - `B_Gram`
  - `A0`
  - `plain_confusion_cache_knn`
  - `plain_confusion_centroid`
  - `centroid_linkage`

Needed:

- Move baselines into a method registry.
- Keep `building_hierarchy.py` clean and configurable.
- Avoid copying old v13/v14/v15 experiment scripts into the new open-source entry.

### 7. Cache Metadata and Stale Cache Protection

Status: **done** #update

Problem:

- Current cache files are named simply, e.g. `train_dino.npy`.
- Changing `gamma`, representation, dataset, subset, or data root can accidentally reuse stale cache.

Needed:

- Add cache metadata containing:
  - dataset
  - split
  - representation
  - gamma
  - sample index hash
  - label hash or class count
  - feature path or feature fingerprint
- Refuse cache reuse when metadata does not match.

Done: #add

- `building_hierarchy.py` now writes one `.meta.json` next to every cache `.npy`.
- Cache reuse requires exact metadata match; missing or mismatched metadata recomputes and overwrites cache.
- Metadata covers dataset, split, reps, gamma, compute dtype, class count, leave-one-out mode, array shapes, label hash, sample index hashes, and feature hashes.
- `tests/test_cache_metadata.py` covers reuse, gamma mismatch, label mismatch, and missing metadata.

### 8. README and Baseline Command Documentation

Status: **partially done**

Done:

- Added basic copy-paste commands for CIFAR-100, ImageNet, and iNat21.

Needed:

- Add expected sample counts for smoke and full runs.
- Add expected key metrics for known-good baselines.
- Document taxonomy availability:
  - CIFAR-100: available
  # - ImageNet: fine metrics available, WordNet pending
  - ImageNet: fine and WordNet taxonomy metrics available #update
  # - iNat21: adapter added, taxonomy evaluation wiring pending
  - iNat21: adapter and multi-level taxonomy evaluation available #update
- Document strict representation path behavior.

## Recommended Next Order

# 1. Add the generic multi-level taxonomy data contract and evaluation helper.
# 2. Wire iNat21 taxonomy evaluation through that contract and verify one row per taxonomy level.
# 3. Port ImageNet WordNet taxonomy through the same contract and compare against `v14_external_wordnet_fixed_results.csv`.
# 4. Add experiment script mode visibility and README sample-count/taxonomy documentation.
1. Add cache metadata protection. #update
2. Add method registry for non-selected_D1 baselines. #update
