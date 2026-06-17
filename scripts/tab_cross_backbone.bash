#!/usr/bin/env bash
# Reproduce tab:cross-backbone — Cross-backbone DCH on CIFAR-100 (gamma=5)
# CLIP-ViT/L14 only, DINOv2 only, DINOv2+CLIP fused
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction/tab_cross_backbone}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$OUT_DIR"

echo "=== tab:cross-backbone: Cross-Backbone DCH on CIFAR-100 ==="
echo ""

cd "$PROJECT_DIR"
exec python "${SCRIPT_DIR}/experiments/tab_cross_backbone.py" \
    --data-root "$DATA_ROOT" \
    --out-dir "$OUT_DIR" \
    --device "$DEVICE"
