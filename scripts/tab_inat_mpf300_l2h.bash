#!/usr/bin/env bash
# Reproduce tab:inat-mpf300-l2h — iNat21 mpf(300) coarse-level comparison
# DCH vs L2H-TURTLE vs TURTLE level-specific at order/class/phylum/kingdom
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction/tab_inat_mpf300_l2h}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$OUT_DIR"

echo "=== tab:inat-mpf300-l2h: iNat21 mpf(300) Coarse-Level Comparison ==="
echo "Requires iNat21 mpf(300) cache + TURTLE checkpoints."
echo ""
echo "DCH row: tab_imagenet_nmi.py inat21 with --regimes mpf300"
echo "L2H-TURTLE row: requires trained TURTLE on iNat21 (separate pipeline)"

# Check existing
EXISTING="${PROJECT_DIR}/outputs/v41_gamma20_inat_ddof1"
if [ -f "$EXISTING/inat_mpf300_5seed_wide.csv" ]; then
    echo ""
    echo "Found existing results:"
    cat "$EXISTING/inat_mpf300_5seed_wide.csv" | head -15
    cp "$EXISTING/inat_mpf300_5seed_wide.csv" "$OUT_DIR/"
    cp "$EXISTING/inat_mpf300_5seed_raw_long.csv" "$OUT_DIR/"
    echo "Copied to ${OUT_DIR}/"
else
    echo ""
    echo "Existing results not found."
    echo "Note: tab:inat-mpf300-l2h also includes L2H-TURTLE and TURTLE level-specific"
    echo "rows which require separate training pipelines not in this repository."
fi
