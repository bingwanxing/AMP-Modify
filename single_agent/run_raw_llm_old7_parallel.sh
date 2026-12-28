#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
amp_load_project_env

PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_RAW_LLM_OLD7_OUTPUT_ROOT:-$ROOT/outputs/raw_llm_old7_seed42_44_20261227}"
CASES=(C2 C3 C4 C5 C6 C8 C10)
SEEDS=(42 43 44)

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM=false

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }

mkdir -p "$OUTPUT_ROOT/logs"
exec 9>"$OUTPUT_ROOT/.runner.lock"
if ! flock -n 9; then
  echo "Another Raw-LLM old-7 runner is already active: $OUTPUT_ROOT" >&2
  exit 5
fi

run_case() {
  local seed="$1" case="$2" seed_root log
  seed_root="$OUTPUT_ROOT/seed${seed}"
  log="$OUTPUT_ROOT/logs/seed${seed}_${case}.log"
  mkdir -p "$seed_root"
  printf '[seed%s] START %s\n' "$seed" "$case"
  if AMP_PLANNER_SEED="$seed" \
    "$PYTHON" -m single_agent.proposal_benchmark run \
      --output-root "$seed_root" --method raw_llm --case "$case" \
      >"$log" 2>&1; then
    printf '[seed%s] FINISH %s status=0 log=%s\n' "$seed" "$case" "$log"
    return 0
  fi
  local exit_code=$?
  printf '[seed%s] FINISH %s status=%s log=%s\n' "$seed" "$case" "$exit_code" "$log" >&2
  return "$exit_code"
}

failures=0
for seed in "${SEEDS[@]}"; do
  printf 'Starting seed%s phase with %s CASE workers\n' "$seed" "${#CASES[@]}"
  pids=()
  for case in "${CASES[@]}"; do
    run_case "$seed" "$case" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
      failures=$((failures + 1))
    fi
  done
  printf 'Finished seed%s phase\n' "$seed"
done

if (( failures > 0 )); then
  echo "Raw-LLM old-7 completed with $failures failed worker(s)." >&2
  exit 1
fi
echo "Raw-LLM old-7 completed for seeds 42, 43, 44. Output: $OUTPUT_ROOT"
