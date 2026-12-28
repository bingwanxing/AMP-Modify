#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
COMMAND="${1:-all}"
OUTPUT_ROOT="${AMP_ABLATION_OUTPUT_ROOT:-outputs/planner_evaluator_ablation_8case}"
CASE_ARGS=(
  --case C2 --case C3 --case C4 --case C5
  --case C6 --case C8 --case C9 --case C10
)

cd "$PROJECT_ROOT"

progress() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')" "$*"
}

case "$COMMAND" in
  all)
    if [[ "${AMP_ABLATION_SKIP_TESTS:-0}" == "1" ]]; then
      progress "Using previously passed preflight tests"
    else
      progress "Starting preflight single_agent tests"
      "$SCRIPT_DIR/run_single_agent.sh" test
      progress "Preflight tests passed"
    fi
    progress "Starting 8-case, 3-arm ablation"
    "$SCRIPT_DIR/run_single_agent.sh" proposal-ablation run \
      --output-root "$OUTPUT_ROOT" \
      --method all \
      "${CASE_ARGS[@]}"
    progress "Ablation and offline metrics completed"
    ;;
  baseline|no_llm|no_evaluator)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-ablation run \
      --output-root "$OUTPUT_ROOT" \
      --method "$COMMAND" \
      "${CASE_ARGS[@]}"
    ;;
  report)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-ablation-report \
      --output-root "$OUTPUT_ROOT"
    ;;
  *)
    echo "Usage: ./single_agent/run_ablation.sh {all|baseline|no_llm|no_evaluator|report}" >&2
    exit 2
    ;;
esac
