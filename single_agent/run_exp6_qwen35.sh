#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_QWEN35_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/qwen35_50x150_seed42_44}"
NORMALIZE_PAYLOAD_ALIASES="${AMP_EXP6_QWEN35_NORMALIZE_PAYLOAD_ALIASES:-0}"
MODEL_SELECTION="${AMP_EXP6_QWEN35_MODELS:-both}"
RETRY_FROM_ROOT="${AMP_EXP6_QWEN35_RETRY_FROM_ROOT:-}"
RETRY_FAILURES="${AMP_EXP6_QWEN35_RETRY_FAILURES:-}"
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
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null

case "$MODEL_SELECTION" in
  both) models=("Qwen/Qwen3.5-9B" "Qwen/Qwen3.5-27B") ;;
  9b) models=("Qwen/Qwen3.5-9B") ;;
  27b) models=("Qwen/Qwen3.5-27B") ;;
  *) echo "AMP_EXP6_QWEN35_MODELS must be both, 9b, or 27b" >&2; exit 2 ;;
esac
cases=(C2 C3 C4 C5 C6 C8 C10)
seeds=(42 43 44)
normalize_args=()
if [[ "$NORMALIZE_PAYLOAD_ALIASES" == 1 ]]; then
  normalize_args+=(--normalize-payload-aliases)
elif [[ "$NORMALIZE_PAYLOAD_ALIASES" != 0 ]]; then
  echo "AMP_EXP6_QWEN35_NORMALIZE_PAYLOAD_ALIASES must be 0 or 1" >&2
  exit 2
fi

summarize() {
  "$PYTHON" -m single_agent.exp6_benchmark --output-root "$OUTPUT_ROOT" summarize \
    --profile qwen35 --output-dir "$OUTPUT_ROOT/analysis"
}

run_case() {
  local case="$1"
  local model seed folder status report
  local logs="$OUTPUT_ROOT/batch_logs"
  mkdir -p "$logs"
  for model in "${models[@]}"; do
    for seed in "${seeds[@]}"; do
      [[ ! -e "$OUTPUT_ROOT/STOP_CREDIT" && ! -e "$OUTPUT_ROOT/STOP_FATAL" ]] || return 0
      folder="$OUTPUT_ROOT/${case}_seed${seed}_${model//\//_}"
      if [[ -n "$RETRY_FROM_ROOT" ]]; then
        report="$RETRY_FROM_ROOT/${case}_seed${seed}_${model//\//_}/run-report.json"
        if [[ ! -s "$report" ]] || ! "$PYTHON" -c \
          'import json,sys; from single_agent.exp6_benchmark import classify_failure; r=json.load(open(sys.argv[1])); sys.exit(0 if r.get("status")=="FAILED" and classify_failure(r.get("error")) in sys.argv[2].split(",") else 1)' \
          "$report" "$RETRY_FAILURES"; then
          echo "Skipping non-retryable base cell: $model $case seed$seed" >&2
          continue
        fi
      fi
      if [[ -e "$folder" ]]; then
        if [[ ! -s "$folder/run-report.json" ]]; then
          echo "Incomplete result needs review: $folder" >&2
          touch "$OUTPUT_ROOT/STOP_FATAL"
          return 0
        fi
        status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$folder/run-report.json")"
        if [[ "$status" == COMPLETED ]]; then
          if [[ ! -s "$folder/final-state.json" ]]; then
            echo "Missing final checkpoint: $folder" >&2
            touch "$OUTPUT_ROOT/STOP_FATAL"
            return 0
          fi
        elif [[ "$status" != FAILED ]]; then
          echo "Unexpected existing status: $folder ($status)" >&2
          touch "$OUTPUT_ROOT/STOP_FATAL"
          return 0
        fi
        echo "Already recorded: $model $case seed$seed ($status)" >&2
        if "$PYTHON" -c 'import json,sys; sys.exit(0 if "planner HTTP 402:" in json.load(open(sys.argv[1])).get("error", "") else 1)' "$folder/run-report.json"; then
          touch "$OUTPUT_ROOT/STOP_CREDIT"
          return 0
        fi
        continue
      fi

      echo "Starting: $model $case seed$seed" >&2
      if ! "$PYTHON" -m single_agent.exp6_benchmark --output-root "$OUTPUT_ROOT" run \
        --case "$case" --model "$model" --seed "$seed" \
        "${normalize_args[@]}" \
        >> "$logs/${case}.log" 2>&1; then
        echo "Recorded failed run: $model $case seed$seed" >&2
      fi
      report="$folder/run-report.json"
      if [[ ! -s "$report" ]]; then
        echo "Run did not produce an auditable report: $folder" >&2
        touch "$OUTPUT_ROOT/STOP_FATAL"
        return 0
      fi
      if "$PYTHON" -c 'import json,sys; sys.exit(0 if "planner HTTP 402:" in json.load(open(sys.argv[1])).get("error", "") else 1)' "$report"; then
        touch "$OUTPUT_ROOT/STOP_CREDIT"
        return 0
      fi
    done
  done
}

mkdir -p "$OUTPUT_ROOT"
for case in "${cases[@]}"; do
  run_case "$case" &
done
wait

summarize

if [[ -e "$OUTPUT_ROOT/STOP_CREDIT" ]]; then
  echo "Account credit exhausted; remaining cells were not started." >&2
  exit 3
fi
if [[ -e "$OUTPUT_ROOT/STOP_FATAL" ]]; then
  echo "A worker failed before writing an auditable run report." >&2
  exit 4
fi
