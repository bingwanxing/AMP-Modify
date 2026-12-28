#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
INPUT_ROOT="${AMP_RUN1_INPUT_ROOT:-$PROJECT_ROOT/outputs/planner_evaluator_ablation_8case}"
OUTPUT_ROOT="${AMP_RUN1_OUTPUT_ROOT:-$INPUT_ROOT/run1_reanalysis}"
KNOWLEDGE_DB="${AMP_KNOWLEDGE_DATABASE:-$PROJECT_ROOT/artifacts/knowledge/v1.0.0/amp_matched_pairs.sqlite}"

source "$PROJECT_ROOT/scripts/runtime.sh"
amp_activate_environment
python -m single_agent.run1_reanalysis \
  --input-root "$INPUT_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --knowledge-db "$KNOWLEDGE_DB"
