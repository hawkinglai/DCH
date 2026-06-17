#!/usr/bin/env bash
# Reproduce tab:cifar-main — CIFAR-100 hierarchy recovery at K=20 (all methods)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction}"
DEVICE="${DEVICE:-cuda}"

cd "$PROJECT_DIR"
exec python "${SCRIPT_DIR}/experiments/tab_cifar_main.py" \
    --data-root "$DATA_ROOT" \
    --out-dir "$OUT_DIR" \
    --device "$DEVICE" \
    --skip-table2 --skip-gamma --skip-linkage
