#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
amp_load_project_env
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/aurein_generation/assets/generation"
export AMP_JIAYIFILTER_ROOT="$ROOT/extra_data/aurein"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
COMMAND="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$COMMAND" == test ]]; then
  bash -n "$0"
  exec python -m unittest single_agent.tests.test_aurein_generation -v
fi
OUTPUT_ROOT="${AMP_AUREIN_GENERATION_OUTPUT_ROOT:-$ROOT/outputs/aurein_generation_seed42_51_20261212_v2}"
exec python -u -m experiments.aurein_generation.run "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
