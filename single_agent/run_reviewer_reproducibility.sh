#!/usr/bin/env bash
# Direct local execution: no Slurm or srun. Model inference requires GPU/assets.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_REVIEWER_REPRO_ROOT:-$ROOT/outputs/reproducibility}"

cd "$ROOT"
if [[ -f .env.local ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env.local
  set +a
fi
# This experiment uses Chat Completions; some local configurations end at /v1/responses.
if [[ "${OPENAI_BASE_URL:-}" == */responses ]]; then
  export OPENAI_BASE_URL="${OPENAI_BASE_URL%/responses}"
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Conda Python not found: $PYTHON" >&2
  exit 2
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY is required for the direct planner transport" >&2
  exit 2
fi
"$PYTHON" -m single_agent.cli validate-screening-assets

export AMP_GENERATION_SEED=42 AMP_PLANNER_SEED=42
for run in 1 2 3; do
  for case in 2 3 4 5 6 7 8 9 10; do
    state="single_agent/examples/case${case}_"
    case "$case" in
      2) state+="r4f4_state.json" ;;
      3|6) state+="melittin_state.json" ;;
      4) state+="cecropin_a_cec_0_state.json" ;;
      5) state+="cga_n9_state.json" ;;
      7|8) state+="idr_1018_state.json" ;;
      9) state+="ac_pmap_12_24_state.json" ;;
      10) state+="buft_state.json" ;;
    esac
    folder="$OUTPUT_ROOT/run${run}/single_agent_case${case}_100"
    if [[ -e "$folder/final-state.json" ]]; then
      echo "Refusing to overwrite existing experiment: $folder" >&2
      exit 2
    fi
    "$PYTHON" -m single_agent.cli run "$state" \
      --output "$folder/final-state.json" --max-steps 12 \
      --generate-budget 20 --refine-budget 20 --diversify-budget 20 \
      --stagnation-limit 8 --max-uncertainty 1.0
    "$PYTHON" -m single_agent.case_recall fill "$folder/final-state.json" \
      --output "$folder/final-state.json" --target 100 --max-steps 8
  done
done
"$PYTHON" -m single_agent.reviewer_experiments \
  --panel outputs/extra_cases/q8_extra_11/cases.json \
  --repro-root "$OUTPUT_ROOT"
