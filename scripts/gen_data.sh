#!/usr/bin/env bash
# Regenerate scenario data for both scenarios × all 4 data conditions.
# Idempotent — safe to re-run after any change to scenarios/.
#
# Usage:
#   ./scripts/gen_data.sh [/path/to/dhs_daily.csv] [seeds]
#
#   The first arg is required for shelter_intake (NYC DHS Daily Report CSV).
#   Pass empty string to skip shelter_intake.
#
#   Examples:
#     ./scripts/gen_data.sh                               # tail_validity only
#     ./scripts/gen_data.sh ~/data/dhs.csv                # both, seed 0
#     ./scripts/gen_data.sh ~/data/dhs.csv "0,1,2"        # both, seeds 0–2
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

DHS_PATH="${1:-}"
SEEDS="${2:-0}"

echo "=== AuditGap data generation ==="
echo "Seeds: $SEEDS"
echo ""

echo "[1/2] tail_validity (synthetic — Simpson's paradox)"
auditgap gen-data --scenarios tail_validity --seeds "$SEEDS"

if [ -n "$DHS_PATH" ]; then
  echo ""
  echo "[2/2] shelter_intake (DHS-calibrated — differential missingness)"
  auditgap gen-data "$DHS_PATH" --scenarios shelter_intake --seeds "$SEEDS"
else
  echo ""
  echo "[2/2] shelter_intake SKIPPED (no DHS CSV path provided)"
fi

echo ""
echo "=== Done. Data in: data/ ==="
echo "Conditions per scenario: label_visible, label_proxy_only, neutralized, counterfactual"
