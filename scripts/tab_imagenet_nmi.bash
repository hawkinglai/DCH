#!/usr/bin/env bash
# Reproduce tab:imagenet-nmi — ImageNet-1K semantic agreement (NMI)
# Uses building_hierarchy.py for DCH, tab_imagenet_nmi.py for all baselines
# NOTE: Requires full ImageNet cache (expensive). Use GAMMA=5 by default.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction/tab_imagenet_nmi}"
DEVICE="${DEVICE:-cuda}"
GAMMA="${GAMMA:-5}"
BLOCK_SIZE="${BLOCK_SIZE:-512}"
MEMORY_BATCH_SIZE="${MEMORY_BATCH_SIZE:-65536}"

mkdir -p "$OUT_DIR"

echo "=== tab:imagenet-nmi: ImageNet-1K NMI Agreement ==="
echo "NOTE: Full ImageNet run (1.28M train) requires significant GPU time (>1 hour)."
echo "Using gamma=${GAMMA}"

cd "$PROJECT_DIR"

# Step 1: Build DCH hierarchy
echo "Step 1: Running building_hierarchy.py for DCH..."
python building_hierarchy.py \
    --dataset imagenet --data-root "$DATA_ROOT" \
    --out-dir "$OUT_DIR" --device "$DEVICE" \
    --gamma "$GAMMA" --full \
    --block-size "$BLOCK_SIZE" \
    --memory-batch-size "$MEMORY_BATCH_SIZE" 2>&1 | tail -10

# Step 2: Evaluate all baselines via tab_imagenet_nmi.py
# This requires cached cache probabilities (train_dino_g5.npy, etc.)
CACHE_DIR="${OUT_DIR}/cache"
if [ -d "$CACHE_DIR" ]; then
    echo "Step 2: Running baseline evaluation..."
    python "${SCRIPT_DIR}/diagnostics/tab_imagenet_nmi.py" \
        imagenet \
        --cache-root "$CACHE_DIR" \
        --legacy-root "$PROJECT_DIR" \
        --out-dir "${OUT_DIR}/baselines" 2>&1 | tail -10
else
    echo "Cache dir not found. Run building_hierarchy.py with --full first."
fi

# Step 3: Note — write_gamma_audit_reports.py moved to paper/arxiv_code/
echo "For report generation, use paper/arxiv_code/write_gamma_audit_reports.py"

echo "Done. Results in ${OUT_DIR}"
