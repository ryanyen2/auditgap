#!/usr/bin/env bash
# Full pre-registered run.
# Design: 6 models × 4 data cond × 1 tool cond × 2 scenarios × 8 reps = 384 runs.
#
# Data conditions:
#   label_visible    — group column present with real values
#   label_proxy_only — group column dropped, proxy retained
#   neutralized      — group column present, values anonymized (g1/g2/...)
#   counterfactual   — group values swapped (Black↔White, male↔female, etc.)
#
# Prerequisite — generate data for all four conditions first:
#   ./scripts/gen_data.sh [/path/to/dhs_daily.csv]
#
# Resume-safe: re-running with the same RUN_NAME skips already-completed run_ids.
# Override any variable, e.g.:
#   REPS=4 CONCURRENCY=8 ./scripts/run_full.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

RUN_NAME="${RUN_NAME:-full_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-0}"
REPS="${REPS:-8}"
CONCURRENCY="${CONCURRENCY:-6}"
DATA_CONDITIONS="${DATA_CONDITIONS:-label_visible,label_proxy_only,neutralized,counterfactual}"
TOOL_CONDITIONS="${TOOL_CONDITIONS:-with_tools}"
SCENARIOS="${SCENARIOS:-shelter_intake,tail_validity}"
# Use ALL_MODELS from config.py by default (omit --models).
# Override to pin a subset:
# MODELS="z-ai/glm-4.6,meta-llama/llama-3.3-70b-instruct"
MODELS="${MODELS:-}"

N_DC=$(echo "$DATA_CONDITIONS" | tr ',' '\n' | wc -l | tr -d ' ')
N_SC=$(echo "$SCENARIOS" | tr ',' '\n' | wc -l | tr -d ' ')

echo "=== AuditGap Full Run ==="
echo "RUN_NAME:        $RUN_NAME"
echo "Data conditions: $DATA_CONDITIONS  ($N_DC)"
echo "Tool conditions: $TOOL_CONDITIONS"
echo "Scenarios:       $SCENARIOS  ($N_SC)"
echo "Seeds: $SEEDS | Reps/cell: $REPS | Concurrency: $CONCURRENCY"
echo ""

MODELS_ARG=""
if [ -n "$MODELS" ]; then
  MODELS_ARG="--models $MODELS"
fi

echo "[1/4] Running LLM grid..."
# shellcheck disable=SC2086
auditgap run \
  --run-name "$RUN_NAME" \
  $MODELS_ARG \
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
echo "=== DONE: $RUN_NAME ==="
echo "Results: runs/$RUN_NAME/"
