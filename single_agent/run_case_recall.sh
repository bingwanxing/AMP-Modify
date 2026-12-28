#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
COMMAND="${1:-all}"
AUTONOMOUS_STEPS=12

case_state() {
  case "$1" in
    2) echo "single_agent/examples/case2_r4f4_state.json" ;;
    3) echo "single_agent/examples/case3_melittin_state.json" ;;
    4) echo "single_agent/examples/case4_cecropin_a_cec_0_state.json" ;;
    5) echo "single_agent/examples/case5_cga_n9_state.json" ;;
    6) echo "single_agent/examples/case6_melittin_state.json" ;;
    7) echo "single_agent/examples/case7_idr_1018_state.json" ;;
    8) echo "single_agent/examples/case8_idr_1018_state.json" ;;
    9) echo "single_agent/examples/case9_ac_pmap_12_24_state.json" ;;
    10) echo "single_agent/examples/case10_buft_state.json" ;;
    *) echo "Unknown case number: $1" >&2; return 2 ;;
  esac
}

run_case() {
  local number="$1"
  local state
  local output_dir="outputs/single_agent_case${number}_100"
  local run_input
  local completed_iterations=0
  local generated_count=0
  local remaining_steps="$AUTONOMOUS_STEPS"
  state="$(case_state "$number")"
  run_input="$state"
  mkdir -p "$output_dir"
  if [[ -f "$output_dir/final-state.json" && "${AMP_CASE_FORCE:-0}" != "1" ]]; then
    generated_count="$(jq -r '.search.candidate_statistics.num_generated' "$output_dir/final-state.json")"
    completed_iterations="$(jq -r '.search.iteration' "$output_dir/final-state.json")"
    if (( generated_count < 100 && completed_iterations < AUTONOMOUS_STEPS )); then
      run_input="$output_dir/final-state.json"
      remaining_steps=$((AUTONOMOUS_STEPS - completed_iterations))
    else
      remaining_steps=0
    fi
  fi
  if [[ "${AMP_CASE_FORCE:-0}" == "1" ]]; then
    run_input="$state"
    remaining_steps="$AUTONOMOUS_STEPS"
  fi
  if (( remaining_steps > 0 )); then
    "$SCRIPT_DIR/run_single_agent.sh" run "$run_input" \
      --output "$output_dir/final-state.json" \
      --max-steps "$remaining_steps" \
      --generate-budget 20 \
      --refine-budget 20 \
      --diversify-budget 20 \
      --stagnation-limit 8 \
      --max-uncertainty 1.0
  fi
  "$SCRIPT_DIR/run_single_agent.sh" case-fill \
    "$output_dir/final-state.json" \
    --output "$output_dir/final-state.json" \
    --target 100 \
    --max-steps 8
}

cd "$PROJECT_ROOT"

case "$COMMAND" in
  prepare)
    "$SCRIPT_DIR/run_single_agent.sh" case-prepare
    ;;
  report)
    "$SCRIPT_DIR/run_single_agent.sh" case-report
    ;;
  all)
    "$SCRIPT_DIR/run_single_agent.sh" case-prepare
    for number in {2..10}; do
      run_case "$number"
    done
    "$SCRIPT_DIR/run_single_agent.sh" case-report
    ;;
  [2-9]|10)
    "$SCRIPT_DIR/run_single_agent.sh" case-prepare
    run_case "$COMMAND"
    "$SCRIPT_DIR/run_single_agent.sh" case-report --allow-missing
    ;;
  *)
    echo "Usage: ./single_agent/run_case_recall.sh {all|prepare|report|2|3|4|5|6|7|8|9|10}" >&2
    exit 2
    ;;
esac
