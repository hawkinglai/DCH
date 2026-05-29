# Torch PCFH

Torch PCFH builds cache-response hierarchies from pre-extracted visual features. The experiment scripts are thin wrappers around `building_hierarchy.py`; use environment variables to point them at your data and runtime.

## Expected Data Layout

The default layout under `DATA_ROOT` is:

```text
DATA_ROOT/
  labels/
    cifar100_train.npy
    cifar100_val.npy
    imagenet_train.npy
    imagenet_val.npy
    imagenet_wordnet_taxonomy.json
    inat21_family_train_labels.npy
    inat21_family_val_labels.npy
  representations/
    dinov2/
      cifar100_train.npy
      cifar100_val.npy
      imagenet_train.npy
      imagenet_val.npy
      inat21_train.npy
      inat21_val.npy
    clipvitL14/
      cifar100_train.npy
      cifar100_val.npy
      imagenet_train.npy
      imagenet_val.npy
      inat21_train.npy
      inat21_val.npy
```

Labels are loaded only from `DATA_ROOT/labels`. Representation files are loaded only from `DATA_ROOT/representations/<rep>`. Keep CLIP features under `DATA_ROOT/representations/clipvitL14`.

## Environment

```bash
conda activate stc
# or prefix commands with: conda run -n stc
```

Common variables:

```bash
export ROOT=/home/p2109416/torch_PCFH
export DATA_ROOT=$ROOT/data
export DEVICE=cuda
export DINO_REP=dinov2
export CLIP_REP=clipvitL14
export GAMMA=5
```

## CIFAR-100

Smoke run:

```bash
cd $ROOT
bash exps/cifar.sh
```

Full run:

```bash
cd $ROOT
FULL=1 bash exps/cifar.sh
```

Local CPU example:

```bash
ROOT=/home/haijianlai/mrfh/PCFH_torch DATA_ROOT=/home/haijianlai/mrfh/data DEVICE=cpu CLIP_REP=clipvitL14 conda run -n stc bash exps/cifar.sh
```

## ImageNet

Generate the WordNet taxonomy JSON when it is not already present:

```bash
/home/p2109416/miniconda3/envs/stc/bin/python -m nltk.downloader wordnet omw-1.4
python scripts/generate_imagenet_wordnet_taxonomy.py /path/to/ILSVRC2012 --out-dir $DATA_ROOT/labels
```

Smoke run:

```bash
cd $ROOT
bash exps/imagenet.sh
```

Full run:

```bash
cd $ROOT
FULL=1 MEMORY_BATCH_SIZE=65536 BLOCK_SIZE=512 bash exps/imagenet.sh
```

## iNaturalist21

Smoke run:

```bash
cd $ROOT
bash exps/inat21.sh
```

Full run:

```bash
cd $ROOT
FULL=1 MEMORY_BATCH_SIZE=65536 BLOCK_SIZE=512 bash exps/inat21.sh
```

## Gamma Sweeps

The cache builders take a single `gamma`. To sweep values, run the wrapper once per value:

```bash
for gamma in 1 2 5 10; do
  GAMMA=$gamma OUT_DIR=$ROOT/outputs/cifar_gamma_$gamma bash exps/cifar.sh
done
```

## Outputs

Each run writes:

```text
OUT_DIR/<dataset>_selected_d1_results.csv
OUT_DIR/<dataset>_selected_d1_summary.json
OUT_DIR/cache/*.npy
```

The summary JSON contains the resolved config, output path, K grid, and elapsed time. It intentionally does not contain paper-specific reference constants or pass/fail thresholds.
