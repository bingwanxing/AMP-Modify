#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_DEEPSEEK_V4_STREAM_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_streaming_50x150_seed42_44_20261114}"
PRO_PILOT_ROOT="${AMP_EXP6_DEEPSEEK_V4_PRO_PILOT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_pro_streaming_pilot_20261114}"
MATRIX_ROOT="$OUTPUT_ROOT/matrix"
PILOT_REPORT="$PRO_PILOT_ROOT/C6_seed42_deepseek-ai_DeepSeek-V4-Pro/run-report.json"
models=("deepseek-ai/DeepSeek-V4-Flash" "deepseek-ai/DeepSeek-V4-Pro")
cases=(C2 C3 C4 C5 C6 C8 C10)
seeds=(42 43 44)

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$ROOT/.env.siliconflow.local" ]] || {
  echo "Missing .env.siliconflow.local" >&2; exit 2;
}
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

if ! "$PYTHON" - "$PILOT_REPORT" <<'PY'
import json
import pathlib
import sys

report_path = pathlib.Path(sys.argv[1])
if not report_path.is_file():
    raise SystemExit(f"Missing completed Pro streaming pilot: {report_path}")
report = json.loads(report_path.read_text(encoding="utf-8"))
if report.get("status") != "COMPLETED":
    raise SystemExit(f"Pro streaming pilot is not COMPLETED: {report.get('status')}")
state_path = report_path.parent / "final-state.json"
if not state_path.is_file():
    raise SystemExit(f"Missing Pro pilot checkpoint: {state_path}")
PY
then
  exit 3
fi

export AMP_PLANNER_STREAM=1
export AMP_EXP6_PLANNER_TIMEOUT_SECONDS="${AMP_EXP6_PLANNER_TIMEOUT_SECONDS:-300}"
export AMP_EXP6_TIMEOUT_RETRY_LIMIT="${AMP_EXP6_TIMEOUT_RETRY_LIMIT:-2}"
export AMP_EXP6_REQUEST_SLOTS=1
export AMP_JIAYIFILTER_DEVICE=cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

if ! "$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null; then
  echo "Screening asset validation failed; no matrix cells were started." >&2
  exit 2
fi

mkdir -p "$MATRIX_ROOT/batch_logs"
exec 9>"$OUTPUT_ROOT/.matrix-runner.lock"
if ! flock -n 9; then
  echo "Another DeepSeek V4 matrix runner is already active." >&2
  exit 5
fi

status_for() {
  "$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8")).get("status", "UNKNOWN"))' "$1"
}

run_cell() {
  local seed="$1" case="$2" model="$3" slug folder report log exit_code status
  slug="${model//\//_}"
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
        printf 'Skipping terminal cell: seed%s %s %s (%s)\n' "$seed" "$case" "$model" "$status"
        return 0
        ;;
      *)
        local archive_dir="$MATRIX_ROOT/batch_logs/interrupted/${seed}_${case}_${slug}_$(date +%Y%m%dT%H%M%S)_$$"
        mkdir -p "$(dirname "$archive_dir")"
        mv -- "$folder" "$archive_dir"
        printf 'Archived interrupted cell: seed%s %s %s (%s) -> %s\n' \
          "$seed" "$case" "$model" "$status" "$archive_dir"
        ;;
    esac
  fi

  printf 'Starting cell: seed%s %s %s\n' "$seed" "$case" "$model"
  if "$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" run \
      --case "$case" --model "$model" --seed "$seed" >> "$log" 2>&1; then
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
    "$seed" "$case" "$model" "$status" "$exit_code" "$log"
}

for seed in "${seeds[@]}"; do
  for case in "${cases[@]}"; do
    for model in "${models[@]}"; do
      run_cell "$seed" "$case" "$model"
    done
  done
done

if "$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" summarize \
    --profile deepseek-v4 --seeds "${seeds[@]}" --output-dir "$OUTPUT_ROOT/analysis"; then
  echo "Matrix cells processed; final summary is in $OUTPUT_ROOT/analysis"
else
  echo "Matrix cells processed, but summary generation failed; inspect batch logs." >&2
  exit 4
fi
