#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
COMMAND="${1:-all}"
OUTPUT_ROOT="${AMP_PROPOSAL_OUTPUT_ROOT:-outputs/proposal_comparison_100_strict_slots}"
METRICS_OUTPUT_ROOT="${AMP_PROPOSAL_METRICS_OUTPUT_ROOT:-$OUTPUT_ROOT/metrics_8case}"

cd "$PROJECT_ROOT"

case "$COMMAND" in
  all)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-benchmark run \
      --output-root "$OUTPUT_ROOT" \
      --method both
    ;;
  agent|raw_llm)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-benchmark run \
      --output-root "$OUTPUT_ROOT" \
      --method "$COMMAND"
    ;;
  c4-dynamic)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-benchmark run \
      --output-root "${AMP_DYNAMIC_C4_OUTPUT_ROOT:-outputs/dynamic_budget_c4_100}" \
      --method agent \
      --case C4
    ;;
  report)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-benchmark report \
      --output-root "$OUTPUT_ROOT"
    ;;
  metrics)
    "$SCRIPT_DIR/run_single_agent.sh" proposal-metrics \
      --input-root "$OUTPUT_ROOT" \
      --output-root "$METRICS_OUTPUT_ROOT"
    ;;
  *)
    echo "Usage: ./single_agent/run_proposal_benchmark.sh {all|agent|raw_llm|c4-dynamic|report|metrics}" >&2
    exit 2
    ;;
esac
