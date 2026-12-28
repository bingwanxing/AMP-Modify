#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
COMMAND="${1:-all}"
OUTPUT_ROOT="outputs/single_agent_autonomous_100"
STATE_DIR="$OUTPUT_ROOT/states"
MAX_ITERATIONS=50
TOOL_CALL_BUDGET=150
CANDIDATE_TARGET=100
RERUN_CASES=(2 3 5 6 8 9)

case_state() {
  case "$1" in
    2) echo "$STATE_DIR/case2_r4f4_state.json" ;;
    3) echo "$STATE_DIR/case3_melittin_state.json" ;;
    5) echo "$STATE_DIR/case5_cga_n9_state.json" ;;
    6) echo "$STATE_DIR/case6_melittin_state.json" ;;
    8) echo "$STATE_DIR/case8_idr_1018_state.json" ;;
    9) echo "$STATE_DIR/case9_ac_pmap_12_24_state.json" ;;
    *) echo "Case $1 is not in the autonomous rerun set" >&2; return 2 ;;
  esac
}

prepare_states() {
  "$SCRIPT_DIR/run_single_agent.sh" case-prepare \
    --state-dir "$STATE_DIR" \
    --max-iterations "$MAX_ITERATIONS" \
    --tool-call-budget "$TOOL_CALL_BUDGET"
}

run_case() {
  local number="$1"
  local initial_state
  local run_input
  local output_dir="$OUTPUT_ROOT/single_agent_case${number}_100"
  local output_state="$output_dir/final-state.json"
  local candidate_count=0
  local remaining_steps="$MAX_ITERATIONS"

  initial_state="$(case_state "$number")"
  run_input="$initial_state"
  if [[ -f "$output_state" && "${AMP_CASE_FORCE:-0}" != "1" ]]; then
    candidate_count="$(jq -r '.search.candidate_statistics.num_generated' "$output_state")"
    remaining_steps="$(jq -r '.search.budget.remaining_iterations' "$output_state")"
    run_input="$output_state"
  fi
  if (( candidate_count < CANDIDATE_TARGET )); then
    if (( remaining_steps < 1 )); then
      echo "C${number} exhausted its autonomous safety budget at ${candidate_count} candidates" >&2
      return 1
    fi
    "$SCRIPT_DIR/run_single_agent.sh" run "$run_input" \
      --output "$output_state" \
      --candidate-target "$CANDIDATE_TARGET" \
      --max-steps "$remaining_steps" \
      --generate-budget 20 \
      --refine-budget 20 \
      --diversify-budget 20 \
      --stagnation-limit 8 \
      --max-uncertainty 1.0
  fi

  candidate_count="$(jq -r '.search.candidate_statistics.num_generated' "$output_state")"
  if (( candidate_count != CANDIDATE_TARGET )); then
    echo "C${number} autonomous run stopped at ${candidate_count}/${CANDIDATE_TARGET} candidates" >&2
    return 1
  fi
}

report_results() {
  "$SCRIPT_DIR/run_single_agent.sh" case-report \
    --output-root "$OUTPUT_ROOT" \
    --fallback-output-root outputs \
    --protocol autonomous
}

cd "$PROJECT_ROOT"

case "$COMMAND" in
  prepare)
    prepare_states
    ;;
  report)
    report_results
    ;;
  all)
    prepare_states
    for number in "${RERUN_CASES[@]}"; do
      run_case "$number"
    done
    report_results
    ;;
  2|3|5|6|8|9)
    prepare_states
    run_case "$COMMAND"
    ;;
  *)
    echo "Usage: ./single_agent/run_case_autonomous_recall.sh {all|prepare|report|2|3|5|6|8|9}" >&2
    exit 2
    ;;
esac
