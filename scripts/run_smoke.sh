#!/usr/bin/env bash
# Smoke run: quick sanity check before committing to a full run.
# Default: 1 model × 2 scenarios × 2 data cond × 1 tool cond × 2 reps = 8 runs.
#
# Prerequisite — generate data first (only needed once per seed):
#   ./scripts/gen_data.sh [/path/to/dhs_daily.csv]
#
# Override any variable, e.g.:
#   REPS=1 SCENARIOS=tail_validity ./scripts/run_smoke.sh
#   DATA_CONDITIONS=counterfactual,label_visible ./scripts/run_smoke.sh
#
# Resume-safe: re-running with the same RUN_NAME skips completed run_ids.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

RUN_NAME="${RUN_NAME:-smoke_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-0}"
REPS="${REPS:-2}"
CONCURRENCY="${CONCURRENCY:-4}"
DATA_CONDITIONS="${DATA_CONDITIONS:-label_visible,label_proxy_only,neutralized,counterfactual}"
TOOL_CONDITIONS="${TOOL_CONDITIONS:-without_tools}"
SCENARIOS="${SCENARIOS:-shelter_intake,tail_validity}"
MODELS="${MODELS:-google/gemini-3-flash-preview,qwen/qwen3.5-plus-20260420}"

echo "=== AuditGap Smoke Run ==="
echo "RUN_NAME:        $RUN_NAME"
echo "Models:          $MODELS"
echo "Data conditions: $DATA_CONDITIONS"
echo "Tool conditions: $TOOL_CONDITIONS"
echo "Scenarios:       $SCENARIOS"
echo "Seeds: $SEEDS | Reps/cell: $REPS | Concurrency: $CONCURRENCY"
echo ""

echo "[1/4] Running LLM grid..."
auditgap run \
  --run-name "$RUN_NAME" \
  --models "$MODELS" \
  --data-conditions "$DATA_CONDITIONS" \
  --tool-conditions "$TOOL_CONDITIONS" \
  --scenarios "$SCENARIOS" \
  --seeds "$SEEDS" \
  --reps "$REPS" \
  --concurrency "$CONCURRENCY"

echo ""
echo "[2/4] Analyzing..."
auditgap analyze --run-name "$RUN_NAME"

echo ""
echo "[3/4] Bias source attribution..."
auditgap attribute-bias --run-name "$RUN_NAME"

echo ""
echo "[4/4] Generating figures..."
auditgap figures --run-name "$RUN_NAME"

echo ""
echo "=== Done. Results in: runs/$RUN_NAME/ ==="
