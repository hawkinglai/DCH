#!/usr/bin/env bash
# Reproduce tab:l2hdch-cifar — L2H-TURTLE vs DCH on CIFAR-100
# DCH: from building_hierarchy.py (gamma=5 for K=20, gamma=21 for K=100)
# L2H-TURTLE: uses trained TURTLE checkpoints from torch_PCFH
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction/tab_l2hdch_cifar}"
DEVICE="${DEVICE:-cuda}"

echo "=== tab:l2hdch-cifar: L2H-TURTLE vs DCH ==="

# Part 1: DCH at gamma=5, K=20 (from tab_cifar_main) and gamma=21, K=100
DCH_K20_DIR="${OUT_DIR}/dch_k20"
DCH_K100_DIR="${OUT_DIR}/dch_k100"

mkdir -p "$DCH_K20_DIR" "$DCH_K100_DIR"

# DCH gamma=5 K=20
cd "$PROJECT_DIR"
python building_hierarchy.py \
    --dataset cifar100 --data-root "$DATA_ROOT" \
    --out-dir "$DCH_K20_DIR" --device "$DEVICE" \
    --gamma 5 --full 2>&1 | tail -5

# DCH gamma=21 K=100
python building_hierarchy.py \
    --dataset cifar100 --data-root "$DATA_ROOT" \
    --out-dir "$DCH_K100_DIR" --device "$DEVICE" \
    --gamma 21 --full --k-grid 100 2>&1 | tail -5

# Part 2: L2H-TURTLE (requires checkpoints)
TURTLE_CKPT_DIR="${DATA_ROOT}/task_checkpoints/2space/clipvitL14_dinov2/cifar100"
if [ -d "$TURTLE_CKPT_DIR" ]; then
    echo "L2H-TURTLE checkpoints found; running tab_l2hdch_cifar.py..."
    cd "$PROJECT_DIR"
    python scripts/experiments/tab_l2hdch_cifar.py \
        --device "$DEVICE" \
        --skip-gamma --skip-ablation --skip-matrices --skip-linkage \
        2>&1 | grep -E "L2H-TURTLE K=20|L2H-TURTLE K=100|NMI|ARI|ACC|DP"
else
    echo "WARNING: TURTLE checkpoints not found at ${TURTLE_CKPT_DIR}"
    echo "Skipping L2H-TURTLE. DCH results are in ${OUT_DIR}"
fi

echo "Done. Results in ${OUT_DIR}"
