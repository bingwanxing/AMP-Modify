#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
export AMP_CONDA_ENV=ampmodify
amp_activate_environment
amp_load_project_env

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
OUTPUT="$(realpath -m "${AMP_BUFT_OUTPUT_ROOT:-$ROOT/outputs/buft_generation_seed42_44_20261218}")"
export AMP_JIAYIFILTER_ROOT="${AMP_BUFT_CASE_ROOT:-/workspace/jiayi/projects/amp_modification/amp_xiushi/case_v3/buft}"
export AMP_JIAYIFILTER_SEED=20260729
export AMP_JIAYIFILTER_ESM_BATCH_SIZE=8 AMP_JIAYIFILTER_SMILES_BATCH_SIZE=1

if [[ "${1:-all}" == test ]]; then
  bash -n "$0"
  unset AMP_GENERATION_ASSETS_ROOT AMP_SMILES_TEMPLATE_PATH
  python -m pytest -q generation/tests smiles/tests \
    single_agent/tests/test_modification_space.py single_agent/tests/test_jiayifilter.py \
    single_agent/tests/test_parsimony_and_symmetric_ablation.py \
    experiments/buft_generation/test_buft.py
  export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/aurein_generation/assets/generation"
  exec python -m pytest -q single_agent/tests/test_aurein_generation_controls.py
fi

case "${1:-all}" in
  all|preflight|run|"") python -m experiments.buft_generation.assets "$OUTPUT/assets" ;;
esac
if [[ -d "$OUTPUT/assets" ]]; then
  export AMP_GENERATION_ASSETS_ROOT="$OUTPUT/assets/generation"
  export AMP_SMILES_TEMPLATE_PATH="$OUTPUT/assets/structure_templates.json"
fi
exec python -m experiments.buft_generation.run --output-root "$OUTPUT" "$@"
