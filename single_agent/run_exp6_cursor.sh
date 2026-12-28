#!/usr/bin/env bash
# Separate Cursor CLI Agent matrix; does not read or write SiliconFlow Exp-6 outputs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
ENV_FILE="${AMP_EXP6_CURSOR_ENV_FILE:-$ROOT/.env.cursor.local}"
OUTPUT_ROOT="${AMP_EXP6_CURSOR_OUTPUT_ROOT:-$ROOT/outputs/model_comparison/exp6_cursor_cli}"
cd "$ROOT"

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$ENV_FILE" ]] || {
  echo "Missing $ENV_FILE; start from .env.cursor.local.example" >&2; exit 2;
}
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a
[[ -n "${CURSOR_API_KEY:-}" ]] || { echo "Missing CURSOR_API_KEY" >&2; exit 2; }
[[ -n "${AMP_EXP6_CURSOR_MODELS:-}" ]] || {
  echo "Set AMP_EXP6_CURSOR_MODELS to comma-separated Cursor CLI model names" >&2; exit 2;
}

IFS=',' read -r -a models <<< "$AMP_EXP6_CURSOR_MODELS"
for index in "${!models[@]}"; do
  model="${models[$index]}"
  model="${model#"${model%%[![:space:]]*}"}"
  model="${model%"${model##*[![:space:]]}"}"
  [[ -n "$model" ]] || { echo "Empty model name in AMP_EXP6_CURSOR_MODELS" >&2; exit 2; }
  models[$index]="$model"
done
[[ "${#models[@]}" -eq 2 ]] || {
  echo "Exp-6 Cursor matrix requires exactly two model names" >&2; exit 2;
}
[[ "${models[0]}" != "${models[1]}" ]] || {
  echo "Exp-6 Cursor model names must be distinct" >&2; exit 2;
}
[[ "${models[0]//\//_}" != "${models[1]//\//_}" ]] || {
  echo "Exp-6 Cursor model names collide after output-directory normalization" >&2; exit 2;
}

"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null
failures=0
for model in "${models[@]}"; do
  model_dir="${model//\//_}"
  for case in C2 C5 C8 C9; do
    for seed in 42 43 44; do
      folder="$OUTPUT_ROOT/${case}_seed${seed}_${model_dir}"
      if [[ -e "$folder" ]]; then
        [[ -s "$folder/run-report.json" ]] || {
          echo "Incomplete result needs review: $folder" >&2; exit 2;
        }
        status="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$folder/run-report.json")"
        if [[ "$status" == COMPLETED ]]; then
          [[ -s "$folder/final-state.json" ]] || {
            echo "Missing final state: $folder" >&2; exit 2;
          }
        elif [[ "$status" == FAILED ]]; then
          failures=$((failures + 1))
        else
          echo "Incomplete result needs review: $folder ($status)" >&2; exit 2
        fi
        echo "Already recorded: $model $case seed$seed ($status)" >&2
        continue
      fi

      echo "Starting Cursor CLI run: $model $case seed$seed" >&2
      if ! "$PYTHON" -m single_agent.exp6_cursor --output-root "$OUTPUT_ROOT" run \
        --case "$case" --model "$model" --seed "$seed"; then
        failures=$((failures + 1))
      fi
    done
  done
done

"$PYTHON" -m single_agent.exp6_cursor --output-root "$OUTPUT_ROOT" summarize
echo "Recorded failures: $failures" >&2
[[ "$failures" -eq 0 ]]
