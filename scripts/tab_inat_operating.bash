#!/usr/bin/env bash
# Reproduce tab:inat-operating — Flat-cache-selected operating point on iNat21
# Three memory regimes (mpf300, mpf1000, full) at gamma=50
# NOTE: Requires iNat21 gamma=50 cache files. Very expensive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-${PROJECT_DIR}/data}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/outputs/paper_reproduction/tab_inat_operating}"
DEVICE="${DEVICE:-cuda}"

mkdir -p "$OUT_DIR"

echo "=== tab:inat-operating: iNat21 Operating Point (gamma=50) ==="
echo "Requires iNat21 cache files for mpf300, mpf1000, and full regimes at gamma=50."
echo ""

# Check for existing results (copy from v37 if available)
EXISTING="${PROJECT_DIR}/outputs/v37_gamma_protocol_cleanup"
if [ -f "$EXISTING/inat_operating_gamma50.csv" ]; then
    echo "Found existing results in ${EXISTING}"
    cp "$EXISTING/inat_operating_gamma50.csv" "$OUT_DIR/"
    echo "Copied to ${OUT_DIR}/"
    echo ""
    echo "Reference paper values at gamma=50:"
    echo "  mpf(300):  Flat=0.757, Empty=0.0%, Order=0.732, Class=0.667, Phylum=0.664"
    echo "  mpf(1000): Flat=0.811, Empty=0.1%, Order=0.743, Class=0.703, Phylum=0.710"
    echo "  Full:      Flat=0.858, Empty=0.5%, Order=0.771, Class=0.710, Phylum=0.783"
else
    echo "Existing results not found."
    echo ""
    echo "To reproduce from scratch:"
    echo "  1. Build iNat21 gamma=50 cache for mpf300, mpf1000, full regimes:"
    echo "     python diagnostics/build_gamma_grid_caches.py inat21 \\"
    echo "       --data-root ${DATA_ROOT} --cache-root ${OUT_DIR}/cache_g50 \\"
    echo "       --regimes mpf300 mpf1000 full --gammas 50"
    echo "  2. Evaluate taxonomy cuts:"
    echo "     python diagnostics/tab_imagenet_nmi.py inat21 \\"
    echo "       --cache-root ${OUT_DIR}/cache_g50 \\"
    echo "       --data-root ${DATA_ROOT} --out-dir ${OUT_DIR} \\"
    echo "       --regimes mpf300 mpf1000 full"
    echo ""
    echo "NOTE: Paper values above are from the author's pipeline."
    echo "See supplementary for full source-activation sweep."
fi
