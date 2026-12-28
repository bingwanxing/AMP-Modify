#!/usr/bin/env bash
# Isolated 42/43/44-seed runs; C7 excluded by request, no post-budget fill.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_REVIEWER_REPRO_ROOT:-$ROOT/outputs/reproducibility_50x150_seed42_44}"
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
[[ -x "$PYTHON" ]] || { echo "Conda Python unavailable: $PYTHON" >&2; exit 2; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "OPENAI_API_KEY is required" >&2; exit 2; }
[[ "${AMP_PLANNER_TRANSPORT:-direct}" == direct ]] || { echo "Planner must use direct transport" >&2; exit 2; }
[[ "${AMP_GENERATION_TRANSPORT:-direct}" == direct ]] || { echo "Generator must use direct transport" >&2; exit 2; }
[[ "${AMP_GENERATION_API_MODE:-chat_completions}" == chat_completions ]] || {
  echo "Generator must use Chat Completions for this run" >&2; exit 2;
}
"$PYTHON" -m single_agent.cli validate-screening-assets
export AMP_PLANNER_TEMPERATURE=1.0 AMP_PLANNER_TOP_P=1.0
export AMP_GENERATION_TEMPERATURE=1.0 AMP_GENERATION_TOP_P=1.0

echo "Skipping C7 in all runs at user request" >&2
for run in 1 2 3; do
  seed=$((41 + run))
  export AMP_GENERATION_SEED="$seed" AMP_PLANNER_SEED="$seed"
  for case in 2 3 4 5 6 8 9 10; do
    source="single_agent/examples/case${case}_"
    case "$case" in
      2) source+="r4f4_state.json" ;;
      3|6) source+="melittin_state.json" ;;
      4) source+="cecropin_a_cec_0_state.json" ;;
      5) source+="cga_n9_state.json" ;;
      7|8) source+="idr_1018_state.json" ;;
      9) source+="ac_pmap_12_24_state.json" ;;
      10) source+="buft_state.json" ;;
    esac
    folder="$OUTPUT_ROOT/run${run}/single_agent_case${case}_100"
    if [[ -s "$folder/run-result.json" ]]; then
      [[ -s "$folder/final-state.json" ]] || { echo "Missing final state: $folder" >&2; exit 2; }
      echo "Already finished: run$run C$case" >&2
      continue
    fi
    if [[ -e "$folder/final-state.json" ]]; then
      echo "Unfinished checkpoint needs review; refusing overwrite: $folder" >&2
      exit 2
    fi
    mkdir -p "$folder"
    if [[ -e "$folder/initial-state.json" ]]; then
      "$PYTHON" -m single_agent.reviewer_repro_setup \
        --case "C$case" --source "$source" --seed "$seed" \
        --output "$folder/initial-state.json" --verify-existing > /dev/null
      echo "Verified unfinished initial state: run$run C$case" >&2
    else
      [[ ! -e "$folder/run-config.json" ]] || { echo "Orphan run configuration: $folder" >&2; exit 2; }
      "$PYTHON" -m single_agent.reviewer_repro_setup \
        --case "C$case" --source "$source" --seed "$seed" \
        --output "$folder/initial-state.json" > "$folder/run-config.json"
    fi
    echo "Starting run$run seed$seed C$case" >&2
    "$PYTHON" -m single_agent.cli run "$folder/initial-state.json" \
      --output "$folder/final-state.json" --max-steps 50 --candidate-target 100 \
      --generate-budget 20 --refine-budget 20 --diversify-budget 20 \
      --stagnation-limit 50 --max-uncertainty 1.0 > "$folder/run-result.json"
    echo "Finished run$run seed$seed C$case" >&2
  done
done
"$PYTHON" -m single_agent.reviewer_experiments \
  --panel outputs/extra_cases/q8_extra_11/cases.json --repro-root "$OUTPUT_ROOT" \
  --exclude-c7-repeats
