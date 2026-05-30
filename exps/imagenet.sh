#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ROOT="${ROOT:-${DEFAULT_ROOT}}"
PYTHON="${PYTHON:-python}"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data}"
OUT_DIR="${OUT_DIR:-${ROOT}/outputs/imagenet_smoke}"
DEVICE="${DEVICE:-auto}"
DTYPE="${DTYPE:-float32}"
GAMMA="${GAMMA:-5.0}"
BLOCK_SIZE="${BLOCK_SIZE:-512}"
MEMORY_BATCH_SIZE="${MEMORY_BATCH_SIZE:-}"
SEED="${SEED:-0}"
PER_CLASS_TRAIN="${PER_CLASS_TRAIN:-20}"
PER_CLASS_VAL="${PER_CLASS_VAL:-5}"
FULL="${FULL:-0}"
DINO_REP="${DINO_REP:-dinov2}"
CLIP_REP="${CLIP_REP:-clipvitL14}"

if [[ "$FULL" == "1" ]]; then
  PER_CLASS_TRAIN=0
  PER_CLASS_VAL=0
  if [[ "$OUT_DIR" == "${ROOT}/outputs/imagenet_smoke" ]]; then
    OUT_DIR="${ROOT}/outputs/imagenet_full"
  fi
fi

MODE="smoke" #add
EXPECTED_TRAIN_SAMPLES="20000" #add
EXPECTED_VAL_SAMPLES="5000" #add
if [[ "$FULL" == "1" ]]; then #add
  MODE="full" #add
  EXPECTED_TRAIN_SAMPLES="1281167" #add
  EXPECTED_VAL_SAMPLES="50000" #add
fi #add

mkdir -p "$OUT_DIR"

echo "experiment dataset=imagenet mode=${MODE} FULL=${FULL} PER_CLASS_TRAIN=${PER_CLASS_TRAIN} PER_CLASS_VAL=${PER_CLASS_VAL} expected_train=${EXPECTED_TRAIN_SAMPLES} expected_val=${EXPECTED_VAL_SAMPLES} OUT_DIR=${OUT_DIR}" #add

args=(
  "$ROOT/building_hierarchy.py"
  --dataset imagenet
  --data-root "$DATA_ROOT"
  --out-dir "$OUT_DIR"
  --device "$DEVICE"
  --dtype "$DTYPE"
  --gamma "$GAMMA"
  --block-size "$BLOCK_SIZE"
  --seed "$SEED"
  --per-class-train "$PER_CLASS_TRAIN"
  --per-class-val "$PER_CLASS_VAL"
  --dino-rep "$DINO_REP"
  --clip-rep "$CLIP_REP"
)

if [[ "$FULL" == "1" ]]; then
  args+=(--full)
fi

if [[ -n "${MEMORY_BATCH_SIZE:-}" ]]; then
  args+=(--memory-batch-size "$MEMORY_BATCH_SIZE")
fi

cd "$ROOT"
exec "$PYTHON" "${args[@]}"
