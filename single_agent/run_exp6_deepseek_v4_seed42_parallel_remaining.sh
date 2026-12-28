#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_DEEPSEEK_V4_STREAM_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_streaming_50x150_seed42_44_20261114}"
MATRIX_ROOT="$OUTPUT_ROOT/matrix"
PILOT_REPORT="$ROOT/outputs/model_comparison/deepseek_v4_pro_streaming_pilot_20261114/C6_seed42_deepseek-ai_DeepSeek-V4-Pro/run-report.json"
FLASH_MODEL="deepseek-ai/DeepSeek-V4-Flash"
PRO_MODEL="deepseek-ai/DeepSeek-V4-Pro"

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

if ! "$PYTHON" - "$PILOT_REPORT" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Missing Pro streaming pilot report: {path}")
report = json.loads(path.read_text(encoding="utf-8"))
if (report.get("status"), report.get("model"), report.get("seed"), report.get("stream")) != (
    "COMPLETED", "deepseek-ai/DeepSeek-V4-Pro", 42, True
):
    raise SystemExit("Pro streaming pilot gate did not pass")
PY
then
  exit 3
fi

export AMP_PLANNER_STREAM=1
export AMP_EXP6_PLANNER_TIMEOUT_SECONDS="${AMP_EXP6_PLANNER_TIMEOUT_SECONDS:-300}"
export AMP_EXP6_TIMEOUT_RETRY_LIMIT="${AMP_EXP6_TIMEOUT_RETRY_LIMIT:-2}"
export AMP_EXP6_REQUEST_SLOTS=5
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
  local case="$1" model="$2" slug folder report log status exit_code archive_dir
  slug="${model//\//_}"
  folder="$MATRIX_ROOT/${case}_seed42_${slug}"
  report="$folder/run-report.json"
  log="$MATRIX_ROOT/batch_logs/seed42_${case}_${slug}.log"

  if [[ -e "$folder" ]]; then
    if [[ -s "$report" ]]; then
      status="$(status_for "$report")"
    else
      status="EXISTING_WITHOUT_REPORT"
    fi
    case "$status" in
      COMPLETED|FAILED)
        printf 'Skipping terminal cell: seed42 %s %s (%s)\n' "$case" "$model" "$status"
        return 0
        ;;
      *)
        archive_dir="$MATRIX_ROOT/batch_logs/interrupted/42_${case}_${slug}_$(date +%Y%m%dT%H%M%S%N)_$$"
        mv -- "$folder" "$archive_dir"
        printf 'Archived interrupted cell: seed42 %s %s (%s) -> %s\n' \
          "$case" "$model" "$status" "$archive_dir"
        ;;
    esac
  fi

  printf 'Starting cell: seed42 %s %s\n' "$case" "$model"
  if "$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" run \
      --case "$case" --model "$model" --seed 42 >> "$log" 2>&1; then
    exit_code=0
  else
    exit_code=$?
  fi
  if [[ -s "$report" ]]; then
    status="$(status_for "$report")"
  else
    status="MISSING_REPORT"
  fi
  printf 'Finished cell: seed42 %s %s status=%s exit=%s log=%s\n' \
    "$case" "$model" "$status" "$exit_code" "$log"
}

run_phase() {
  local model="$1"
  shift
  local -a pids=()
  local case pid failures=0
  printf 'Starting parallel phase: seed42 %s (%s cells)\n' "$model" "$#"
  for case in "$@"; do
    run_cell "$case" "$model" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    if wait "$pid"; then
      :
    else
      failures=$((failures + 1))
      printf 'Worker exited nonzero (pid=%s); continuing remaining cells.\n' "$pid"
    fi
  done
  printf 'Finished parallel phase: seed42 %s (worker failures=%s)\n' "$model" "$failures"
}

run_phase "$FLASH_MODEL" C5 C6 C8 C10
run_phase "$PRO_MODEL" C4 C5 C6 C8 C10

if "$PYTHON" -m single_agent.exp6_benchmark --output-root "$MATRIX_ROOT" summarize \
    --profile deepseek-v4 --seeds 42 --output-dir "$OUTPUT_ROOT/analysis"; then
  echo "Seed42 remaining cells processed; summary is in $OUTPUT_ROOT/analysis"
else
  echo "Seed42 cells processed, but summary generation failed; inspect batch logs." >&2
  exit 4
fi
