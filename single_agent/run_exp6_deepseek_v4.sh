#!/usr/bin/env bash
# Full-budget C6/seed42 pilot gates a separate seven-case, seed42 matrix.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_DEEPSEEK_V4_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_50x150_seed42_timeout300_retry2}"
PILOT_ROOT="$OUTPUT_ROOT/pilot_C6_seed42"
MATRIX_ROOT="$OUTPUT_ROOT/matrix"
models=("deepseek-ai/DeepSeek-V4-Pro" "deepseek-ai/DeepSeek-V4-Flash")
cases=(C2 C3 C4 C5 C6 C8 C10)
seeds=(42)
cd "$ROOT"

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f .env.siliconflow.local ]] || { echo "Missing .env.siliconflow.local" >&2; exit 2; }
set -a
# shellcheck disable=SC1091
source .env.siliconflow.local
set +a
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing SiliconFlow key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://api.siliconflow.cn/v1" ]] || {
  echo "Unexpected API endpoint" >&2; exit 2;
}
[[ "${AMP_PLANNER_TRANSPORT:-direct}" == direct ]] || {
  echo "Planner must use direct transport" >&2; exit 2;
}
export AMP_JIAYIFILTER_DEVICE=cpu
export AMP_EXP6_PLANNER_TIMEOUT_SECONDS="${AMP_EXP6_PLANNER_TIMEOUT_SECONDS:-300}"
export AMP_EXP6_TIMEOUT_RETRY_LIMIT="${AMP_EXP6_TIMEOUT_RETRY_LIMIT:-2}"
export AMP_EXP6_REQUEST_SLOTS="${AMP_EXP6_REQUEST_SLOTS:-2}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null

status_for() {
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$1"
}

run_cell() {
  local root="$1" case="$2" model="$3" seed="$4"
  local folder="$root/${case}_seed${seed}_${model//\//_}"
  local report="$folder/run-report.json"
  if [[ -e "$folder" ]]; then
    [[ -s "$report" ]] || { echo "Incomplete output needs review: $folder" >&2; return 4; }
    if [[ "$(status_for "$report")" == COMPLETED ]]; then
      [[ -s "$folder/final-state.json" ]] || {
        echo "Missing final checkpoint: $folder" >&2; return 4;
      }
    fi
    echo "Already recorded: $case $model seed$seed ($(status_for "$report"))" >&2
    return 0
  fi
  echo "Starting: $case $model seed$seed" >&2
  if ! "$PYTHON" -m single_agent.exp6_benchmark --output-root "$root" run \
      --case "$case" --model "$model" --seed "$seed" \
      >> "$root/batch_logs/${case}.log" 2>&1; then
    echo "Recorded failed run: $case $model seed$seed" >&2
  fi
  [[ -s "$report" ]] || { echo "Run did not produce an auditable report: $folder" >&2; return 4; }
}

mkdir -p "$PILOT_ROOT/batch_logs" "$MATRIX_ROOT/batch_logs"
pilot_failed=0
for model in "${models[@]}"; do
  run_cell "$PILOT_ROOT" C6 "$model" 42
  report="$PILOT_ROOT/C6_seed42_${model//\//_}/run-report.json"
  if [[ "$(status_for "$report")" != COMPLETED ]]; then
    echo "Pilot failed for $model. See $report" >&2
    pilot_failed=1
  fi
done
if [[ "$pilot_failed" -ne 0 ]]; then
  echo "Pilot gate failed; full matrix will not start." >&2
  exit 3
fi
echo "Pilot passed for both models; starting fresh 14-cell seed42 matrix." >&2

run_case() {
  local case="$1" model seed report
  for model in "${models[@]}"; do
    for seed in "${seeds[@]}"; do
      [[ ! -e "$MATRIX_ROOT/STOP_CREDIT" && ! -e "$MATRIX_ROOT/STOP_FATAL" ]] || return 0
      if ! run_cell "$MATRIX_ROOT" "$case" "$model" "$seed"; then
        touch "$MATRIX_ROOT/STOP_FATAL"
        return 0
      fi
      report="$MATRIX_ROOT/${case}_seed${seed}_${model//\//_}/run-report.json"
      if "$PYTHON" -c 'import json,sys; sys.exit(0 if "planner HTTP 402:" in json.load(open(sys.argv[1])).get("error", "") else 1)' "$report"; then
        touch "$MATRIX_ROOT/STOP_CREDIT"
        return 0
      fi
    done
  done
}

for case in "${cases[@]}"; do
  run_case "$case" &
done
wait
"$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" summarize \
  --profile deepseek-v4 --seeds 42 --output-dir "$OUTPUT_ROOT/analysis"

[[ ! -e "$MATRIX_ROOT/STOP_CREDIT" ]] || {
  echo "Account credit exhausted; remaining cells were not started." >&2; exit 3;
}
[[ ! -e "$MATRIX_ROOT/STOP_FATAL" ]] || {
  echo "A worker failed before writing an auditable report." >&2; exit 4;
}
