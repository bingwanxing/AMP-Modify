#!/usr/bin/env bash
# Exp-7: External Evaluator Independent Validation
#
# Validates internal evaluator using external AMP activity predictors.
# Does NOT require new wet-lab experiments.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

source "$PROJECT_ROOT/scripts/runtime.sh"
amp_activate_environment

# Configuration
CASES=(C2 C3 C4 C5 C6 C8 C9 C10)
BASE_OUTPUT_DIR="${PROJECT_ROOT}/outputs/planner_evaluator_ablation_8case_run2/cases"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/reviewer_experiments/external_validation"

# External evaluator options:
# 1. sequence_baseline: Simple sequence features (no ML dependencies)
# 2. esm2_pooled: ESM-2 embeddings + linear head (requires ESM-2 model)

EVALUATOR="${1:-sequence_baseline}"

echo "=================================================="
echo "Exp-7: External Evaluator Independent Validation"
echo "=================================================="
echo "Evaluator: ${EVALUATOR}"
echo "Cases: ${CASES[*]}"
echo "Output: ${OUTPUT_DIR}"
echo ""

# Run validation
if [[ "$EVALUATOR" == "sequence_baseline" ]]; then
    python -m single_agent.exp7_external_validation \
        --evaluator sequence_baseline \
        --cases "${CASES[@]}" \
        --base-output-dir "$BASE_OUTPUT_DIR" \
        --output-dir "$OUTPUT_DIR"

elif [[ "$EVALUATOR" == "esm2_pooled" ]]; then
    # Requires ESM-2 model path
    ESM_MODEL_PATH="${AMP_SCREENING_ESM_MODEL:-}"
    if [[ -z "$ESM_MODEL_PATH" ]]; then
        echo "ERROR: AMP_SCREENING_ESM_MODEL environment variable not set"
        echo "Set it to your ESM-2 model directory"
        exit 1
    fi

    python -m single_agent.exp7_external_validation \
        --evaluator esm2_pooled \
        --esm-model-path "$ESM_MODEL_PATH" \
        --cases "${CASES[@]}" \
        --base-output-dir "$BASE_OUTPUT_DIR" \
        --output-dir "$OUTPUT_DIR"
else
    echo "ERROR: Unknown evaluator: $EVALUATOR"
    echo "Available: sequence_baseline, esm2_pooled"
    exit 1
fi

echo ""
echo "Exp-7 complete!"
echo "Results saved to: ${OUTPUT_DIR}"
echo ""
echo "Key outputs:"
echo "  - all_cases_summary.json: Aggregate statistics"
echo "  - {case_id}/feedback_external_ranks.json: Per-candidate external ranks (feedback)"
echo "  - {case_id}/no_feedback_external_ranks.json: Per-candidate external ranks (no-feedback)"
echo "  - {case_id}/summary.json: Case-level comparison"
