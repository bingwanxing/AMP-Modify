#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
set -a
source "$ROOT/.env.local"
set +a
if [[ "${OPENAI_BASE_URL:-}" == */responses ]]; then
  export OPENAI_BASE_URL="${OPENAI_BASE_URL%/responses}"
fi
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing Babelark API key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://babelark.ai/v1" ]] || { echo "Unexpected API endpoint" >&2; exit 2; }
DEFAULT_CASE="$ROOT/../q3_ikq_case_20261113/case"
if [[ ! -d "$DEFAULT_CASE" ]]; then
  DEFAULT_CASE="/workspace/jiayi/projects/amp_modification/amp_xiushi/case"
fi
export AMP_Q3_CASE_ROOT="${AMP_Q3_CASE_ROOT:-$DEFAULT_CASE}"
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/q3_ikq/assets/generation"
export AMP_SMILES_TEMPLATE_PATH="$ROOT/experiments/q3_ikq/assets/structure_templates.q3.json"
export AMP_JIAYIFILTER_ROOT="$AMP_Q3_CASE_ROOT"
export AMP_JIAYIFILTER_DEVICE="${AMP_JIAYIFILTER_DEVICE:-cuda:0}"
export AMP_PLANNER_SEED=42 AMP_GENERATION_SEED=42
export AMP_PLANNER_MODEL="${AMP_PLANNER_MODEL:-gpt-5.6-sol}"
export AMP_PLANNER_TIMEOUT_SECONDS=300
export AMP_Q3_PARSIMONY=1
export AMP_Q3_OUTPUT_ROOT="${AMP_Q3_OUTPUT_ROOT:-$ROOT/outputs/q3_ikq_seed42_parsimony_20261214}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
cd "$ROOT"
"${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}" -m experiments.q3_ikq.run run
"${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}" -m experiments.q3_ikq.run score
