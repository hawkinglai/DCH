#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/home/p2109416/torch_PCFH}"
PYTHON="${PYTHON:-/home/p2109416/miniconda3/envs/stc/bin/python}"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/cifar_smoke}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-float32}"
GAMMA="${GAMMA:-5.0}"
BLOCK_SIZE="${BLOCK_SIZE:-512}"
MEMORY_BATCH_SIZE="${MEMORY_BATCH_SIZE:-}"
SEED="${SEED:-0}"
PER_CLASS_TRAIN="${PER_CLASS_TRAIN:-20}"
PER_CLASS_VAL="${PER_CLASS_VAL:-5}"
FULL="${FULL:-0}"

if [[ "$FULL" == "1" ]]; then
  PER_CLASS_TRAIN=0
  PER_CLASS_VAL=0
  if [[ "$OUT_DIR" == "${ROOT}/outputs/cifar_smoke" ]]; then
    OUT_DIR="${ROOT}/outputs/cifar_full"
  fi
fi

mkdir -p "$OUT_DIR"

FULL_FLAG=""
if [[ "$FULL" == "1" ]]; then
  FULL_FLAG="--full"
fi

MEM_BATCH_ARG=""
if [[ -n "${MEMORY_BATCH_SIZE:-}" ]]; then
  MEM_BATCH_ARG="--memory-batch-size $MEMORY_BATCH_SIZE"
fi

"$PYTHON" "$ROOT/building_hierarchy.py" \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_DIR" \
  --device "$DEVICE" \
  --dtype "$DTYPE" \
  --gamma "$GAMMA" \
  --block-size "$BLOCK_SIZE" \
  $MEM_BATCH_ARG \
  --seed "$SEED" \
  --per-class-train "$PER_CLASS_TRAIN" \
  --per-class-val "$PER_CLASS_VAL" \
  $FULL_FLAG
