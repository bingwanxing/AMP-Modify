#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_DEEPSEEK_V4_STREAM_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_streaming_50x150_seed42_44_20261114}"
MATRIX_ROOT="$OUTPUT_ROOT/matrix"
MODEL="deepseek-ai/DeepSeek-V4-Flash"
CASES=(C2 C3 C4 C5 C6 C8 C10)
SEEDS=(43 44)

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$ROOT/.env.siliconflow.local" ]] || { echo "Missing .env.siliconflow.local" >&2; exit 2; }
set -a
# shellcheck disable=SC1091
source "$ROOT/.env.siliconflow.local"
set +a
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing SiliconFlow key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://api.siliconflow.cn/v1" ]] || {
  echo "Unexpected API endpoint" >&2; exit 2;
}
[[ "${AMP_PLANNER_TRANSPORT:-direct}" == direct ]] || {
  echo "Planner must use direct transport" >&2; exit 2;
}

export AMP_PLANNER_STREAM=1
export AMP_EXP6_PLANNER_TIMEOUT_SECONDS="${AMP_EXP6_PLANNER_TIMEOUT_SECONDS:-300}"
export AMP_EXP6_TIMEOUT_RETRY_LIMIT="${AMP_EXP6_TIMEOUT_RETRY_LIMIT:-2}"
export AMP_EXP6_REQUEST_SLOTS=7
export AMP_JIAYIFILTER_DEVICE=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

if ! "$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null; then
  echo "Screening asset validation failed; no matrix cells were started." >&2
  exit 2
fi

mkdir -p "$MATRIX_ROOT/batch_logs/interrupted"
exec 9>"$OUTPUT_ROOT/.matrix-runner.lock"
if ! flock -n 9; then
  echo "Another DeepSeek V4 matrix runner is already active." >&2
  exit 5
fi

status_for() {
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", "UNKNOWN"))' "$1"
}

run_cell() {
  local seed="$1" case="$2" slug folder report log status exit_code archive_dir
  slug="${MODEL//\//_}"
  folder="$MATRIX_ROOT/${case}_seed${seed}_${slug}"
  report="$folder/run-report.json"
  log="$MATRIX_ROOT/batch_logs/seed${seed}_${case}_${slug}.log"

  if [[ -e "$folder" ]]; then
    if [[ -s "$report" ]]; then
      status="$(status_for "$report")"
    else
      status="EXISTING_WITHOUT_REPORT"
    fi
    case "$status" in
      COMPLETED|FAILED)
        printf 'Skipping terminal cell: seed%s %s %s (%s)\n' "$seed" "$case" "$MODEL" "$status"
        return 0
        ;;
      *)
        archive_dir="$MATRIX_ROOT/batch_logs/interrupted/${seed}_${case}_${slug}_$(date +%Y%m%dT%H%M%S%N)_$$"
        mv -- "$folder" "$archive_dir"
        printf 'Archived interrupted cell: seed%s %s %s (%s) -> %s\n' \
          "$seed" "$case" "$MODEL" "$status" "$archive_dir"
        ;;
    esac
  fi

  printf 'Starting cell: seed%s %s %s\n' "$seed" "$case" "$MODEL"
  if "$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" run \
      --case "$case" --model "$MODEL" --seed "$seed" >> "$log" 2>&1; then
    exit_code=0
  else
    exit_code=$?
  fi
  if [[ -s "$report" ]]; then
    status="$(status_for "$report")"
  else
    status="MISSING_REPORT"
  fi
  printf 'Finished cell: seed%s %s %s status=%s exit=%s log=%s\n' \
    "$seed" "$case" "$MODEL" "$status" "$exit_code" "$log"
}

run_seed() {
  local seed="$1"
  local -a pids=()
  local case pid failures=0
  printf 'Starting Flash seed%s phase: launching %s cases concurrently.\n' \
    "$seed" "${#CASES[@]}"
  for case in "${CASES[@]}"; do
    run_cell "$seed" "$case" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if wait "$pid"; then
      :
    else
      failures=$((failures + 1))
      printf 'Cell worker exited nonzero (pid=%s); continuing this seed.\n' "$pid"
    fi
  done
  printf 'Finished Flash seed%s phase (worker failures=%s).\n' "$seed" "$failures"
}

for seed in "${SEEDS[@]}"; do
  run_seed "$seed"
done

echo "Flash seeds 43 and 44 processed. Per-cell status is in $MATRIX_ROOT/*_seed4[34]_deepseek-ai_DeepSeek-V4-Flash/run-report.json"
