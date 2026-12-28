#!/usr/bin/env bash
# Rerun only the seven Qwen cells previously blocked by provider HTTP 402.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
BASE_ROOT="$ROOT/outputs/model_comparison/formal_50x150_v4"
OUTPUT_ROOT="${AMP_EXP6_RECOVERY_ROOT:-$ROOT/outputs/model_comparison/formal_50x150_v5_credit_recovery}"
SUMMARY_DIR="$OUTPUT_ROOT/combined"
STOP_MARKER="$OUTPUT_ROOT/STOP_CREDIT_EXHAUSTED"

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
[[ ! -e "$STOP_MARKER" ]] || { echo "Credit-stop marker exists: $STOP_MARKER" >&2; exit 2; }
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null
mkdir -p "$OUTPUT_ROOT"

worker() {
  local gpu="$1"
  shift
  local case seed folder report status run_status
  export AMP_JIAYIFILTER_DEVICE="cuda:${gpu}"
  while (( $# )); do
    case="$1"
    seed="$2"
    shift 2
    [[ ! -e "$STOP_MARKER" ]] || return 3
    folder="$OUTPUT_ROOT/${case}_seed${seed}_Qwen_Qwen3.8-27B"
    report="$folder/run-report.json"
    if [[ -e "$folder" ]]; then
      if [[ -s "$report" ]]; then
        status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$report")"
        if [[ "$status" == COMPLETED && -s "$folder/final-state.json" ]]; then
          printf 'Already completed: %s seed%s\n' "$case" "$seed"
          continue
        fi
      fi
      printf 'Existing incomplete/failed recovery output; refusing overwrite: %s\n' "$folder" >&2
      return 2
    fi

    printf 'Starting %s seed%s on GPU %s\n' "$case" "$seed" "$gpu"
    if AMP_JIAYIFILTER_DEVICE="cuda:${gpu}" "$PYTHON" -m single_agent.exp6_benchmark \
      --output-root "$OUTPUT_ROOT" run --case "$case" \
      --model "Qwen/Qwen3.8-27B" --seed "$seed" \
      >> "$OUTPUT_ROOT/worker-gpu${gpu}.log" 2>&1; then
      run_status=0
    else
      run_status=$?
    fi
    if [[ -s "$report" ]]; then
      status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$report")"
      if "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if "planner HTTP 402:" in r.get("error", "") else 1)' "$report"; then
        : > "$STOP_MARKER"
        printf 'HTTP 402; stopped new requests after %s seed%s\n' "$case" "$seed" >&2
        return 3
      fi
      if [[ "$status" == COMPLETED && -s "$folder/final-state.json" ]]; then
        printf 'Completed %s seed%s\n' "$case" "$seed"
      else
        printf 'Recorded %s for %s seed%s (exit %s)\n' "$status" "$case" "$seed" "$run_status" >&2
      fi
    else
      printf 'No run report for %s seed%s (exit %s); stopping this worker\n' \
        "$case" "$seed" "$run_status" >&2
      return 1
    fi
  done
}

worker 0 C5 44 C8 42 C8 44 C9 43 &
worker0_pid=$!
worker 1 C8 43 C9 42 C9 44 &
worker1_pid=$!

batch_status=0
wait "$worker0_pid" || batch_status=1
wait "$worker1_pid" || batch_status=1
mkdir -p "$SUMMARY_DIR"
"$PYTHON" -m single_agent.exp6_benchmark --output-root "$BASE_ROOT" summarize \
  --recovery-root "$OUTPUT_ROOT" --output-dir "$SUMMARY_DIR"
exit "$batch_status"
