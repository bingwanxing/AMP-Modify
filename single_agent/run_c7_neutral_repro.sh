#!/usr/bin/env bash
# Fresh C7 repetitions; the neutral objective remains the default.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_C7_NEUTRAL_ROOT:-$ROOT/outputs/negative_case_c7/neutral_50x150_seed42_44}"
OBJECTIVE="${AMP_C7_OBJECTIVE_DIRECTION:-neutral}"
[[ "$OBJECTIVE" == neutral || "$OBJECTIVE" == improve ]] || {
  echo "Unsupported C7 objective: $OBJECTIVE" >&2; exit 2;
}
cd "$ROOT"
if [[ -f .env.local ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env.local
  set +a
fi
if [[ "${OPENAI_BASE_URL:-}" == */responses ]]; then
  export OPENAI_BASE_URL="${OPENAI_BASE_URL%/responses}"
fi
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing OPENAI_API_KEY" >&2; exit 2; }
[[ "${AMP_PLANNER_TRANSPORT:-direct}" == direct ]] || exit 2
[[ "${AMP_GENERATION_TRANSPORT:-direct}" == direct ]] || exit 2
[[ "${AMP_GENERATION_API_MODE:-chat_completions}" == chat_completions ]] || exit 2
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null
export AMP_PLANNER_TEMPERATURE=1.0 AMP_PLANNER_TOP_P=1.0
export AMP_GENERATION_TEMPERATURE=1.0 AMP_GENERATION_TOP_P=1.0
mkdir -p "$OUTPUT_ROOT"

for run in ${AMP_C7_RUN_IDS:-1 2 3}; do
  [[ "$run" =~ ^[123]$ ]] || { echo "Invalid C7 run ID: $run" >&2; exit 2; }
  seed=$((41 + run))
  export AMP_GENERATION_SEED="$seed" AMP_PLANNER_SEED="$seed"
  folder="$OUTPUT_ROOT/run${run}/single_agent_case7_100"
  if [[ -s "$folder/run-result.json" ]]; then
    [[ -s "$folder/final-state.json" ]] || { echo "Missing final state: $folder" >&2; exit 2; }
    echo "Already completed seed $seed" >&2
    continue
  fi
  if [[ -e "$folder/final-state.json" ]]; then
    echo "Unfinished checkpoint needs review: $folder" >&2
    exit 2
  fi
  mkdir -p "$folder"
  if [[ -e "$folder/initial-state.json" ]]; then
    "$PYTHON" -m single_agent.reviewer_repro_setup \
      --case C7 --source single_agent/examples/case7_idr_1018_state.json \
      --seed "$seed" --objective-direction "$OBJECTIVE" \
      --output "$folder/initial-state.json" --verify-existing > /dev/null
  else
    [[ ! -e "$folder/run-config.json" ]] || { echo "Orphan config: $folder" >&2; exit 2; }
    "$PYTHON" -m single_agent.reviewer_repro_setup \
      --case C7 --source single_agent/examples/case7_idr_1018_state.json \
      --seed "$seed" --objective-direction "$OBJECTIVE" \
      --output "$folder/initial-state.json" > "$folder/run-config.json"
  fi
  echo "Starting C7 $OBJECTIVE seed $seed" >&2
  "$PYTHON" -m single_agent.cli run "$folder/initial-state.json" \
    --output "$folder/final-state.json" --max-steps 50 --candidate-target 100 \
    --generate-budget 20 --refine-budget 20 --diversify-budget 20 \
    --stagnation-limit 50 --max-uncertainty 1.0 > "$folder/run-result.json"
  echo "Completed C7 $OBJECTIVE seed $seed" >&2
done

if [[ -z "${AMP_C7_RUN_IDS:-}" && "$OBJECTIVE" == neutral ]]; then
  "$PYTHON" -m single_agent.c7_neutral_analysis --repro-root "$OUTPUT_ROOT"
fi
