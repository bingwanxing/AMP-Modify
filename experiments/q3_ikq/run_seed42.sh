#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
set -a
source "$ROOT/.env.local"
set +a
# The local Babelark configuration names the Responses endpoint; this planner
# uses Chat Completions, matching the repository's existing run wrappers.
if [[ "${OPENAI_BASE_URL:-}" == */responses ]]; then
  export OPENAI_BASE_URL="${OPENAI_BASE_URL%/responses}"
fi
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing Babelark API key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://babelark.ai/v1" ]] || { echo "Unexpected API endpoint" >&2; exit 2; }
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/q3_ikq/assets/generation"
export AMP_SMILES_TEMPLATE_PATH="$ROOT/experiments/q3_ikq/assets/structure_templates.q3.json"
export AMP_JIAYIFILTER_ROOT="$ROOT/../q3_ikq_case_20261113/case"
export AMP_JIAYIFILTER_DEVICE=cpu
export AMP_PLANNER_SEED=42 AMP_GENERATION_SEED=42
export AMP_PLANNER_MODEL="${AMP_PLANNER_MODEL:-gpt-5.6-sol}"
export AMP_PLANNER_TIMEOUT_SECONDS=300
export AMP_Q3_OUTPUT_ROOT="$ROOT/outputs/q3_ikq_seed42_babelark_card_audited_20261114"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$ROOT"
"${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}" -m experiments.q3_ikq.run run
"${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}" -m experiments.q3_ikq.run score
