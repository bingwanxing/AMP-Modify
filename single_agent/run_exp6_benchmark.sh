#!/usr/bin/env bash
# Full 50-iteration/150-tool-call experiment; skip only verified completed runs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/formal_50x150_v4}"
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
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null
models=("deepseek-ai/DeepSeek-V4.1-Flash" "Qwen/Qwen3.8-27B")
failures=0
for model in "${models[@]}"; do
  for case in C2 C5 C8 C9; do
    for seed in 42 43 44; do
      folder="$OUTPUT_ROOT/${case}_seed${seed}_${model//\//_}"
      if [[ -e "$folder" ]]; then
        [[ -s "$folder/run-report.json" ]] || {
          echo "Incomplete result needs review: $folder" >&2; exit 2;
        }
        status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$folder/run-report.json")"
        if "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if "planner HTTP 402:" in r.get("error", "") else 1)' "$folder/run-report.json"; then
          echo "Account credit exhausted; stopping before further requests: $folder" >&2
          "$PYTHON" -m single_agent.exp6_benchmark --output-root "$OUTPUT_ROOT" summarize
          exit 3
        fi
        if [[ "$status" == COMPLETED ]]; then
          [[ -s "$folder/final-state.json" ]] || { echo "Missing final state: $folder" >&2; exit 2; }
        elif [[ "$status" == FAILED ]]; then
          failures=$((failures + 1))
        else
          echo "Incomplete result needs review: $folder ($status)" >&2; exit 2
        fi
        echo "Already recorded: $model $case seed$seed ($status)" >&2
        continue
      fi
      echo "Starting: $model $case seed$seed" >&2
      if ! "$PYTHON" -m single_agent.exp6_benchmark --output-root "$OUTPUT_ROOT" run \
        --case "$case" --model "$model" --seed "$seed"; then
        failures=$((failures + 1))
        echo "Recorded failed run: $model $case seed$seed" >&2
      fi
      "$PYTHON" -m single_agent.exp6_benchmark --output-root "$OUTPUT_ROOT" summarize
      if "$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(0 if "planner HTTP 402:" in r.get("error", "") else 1)' "$folder/run-report.json"; then
        echo "Account credit exhausted; stopping before further requests: $folder" >&2
        exit 3
      fi
    done
  done
done
echo "Recorded failures: $failures" >&2
[[ "$failures" -eq 0 ]]
