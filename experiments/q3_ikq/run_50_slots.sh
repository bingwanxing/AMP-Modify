#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$ROOT/scripts/runtime.sh"
export AMP_CONDA_ENV=ampmodify
amp_activate_environment
amp_load_project_env
export AMP_Q3_SLOT_BUDGET=50

Q3_DEFAULT_CASE="$ROOT/../q3_ikq_case_20261113/case"
if [[ ! -d "$Q3_DEFAULT_CASE" ]]; then
  Q3_DEFAULT_CASE="/workspace/jiayi/projects/amp_modification/amp_xiushi/case"
fi
export AMP_Q3_CASE_ROOT="${AMP_Q3_CASE_ROOT:-$Q3_DEFAULT_CASE}"
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/q3_ikq/assets/generation"
export AMP_SMILES_TEMPLATE_PATH="$ROOT/experiments/q3_ikq/assets/structure_templates.q3.json"
export AMP_JIAYIFILTER_ROOT="$AMP_Q3_CASE_ROOT"
export AMP_JIAYIFILTER_SEED=20260729
export AMP_JIAYIFILTER_ESM_BATCH_SIZE=8 AMP_JIAYIFILTER_SMILES_BATCH_SIZE=8
export AMP_PLANNER_TIMEOUT_SECONDS=300
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

Q3_OUTPUT="$(realpath -m "${AMP_Q3_50_OUTPUT_ROOT:-$ROOT/outputs/q3_ikq_50slots_seed42_44_20261221}")"
if [[ "${1:-all}" == test ]]; then
  bash -n "$0"
  AMP_Q3_OUTPUT_ROOT="$Q3_OUTPUT" python -m unittest experiments.q3_ikq.test_q3 -v
  exec python -m pytest -q experiments/q3_ikq/test_open_50.py
fi
exec python -m experiments.q3_ikq.open_50 --output-root "$Q3_OUTPUT" "$@"
