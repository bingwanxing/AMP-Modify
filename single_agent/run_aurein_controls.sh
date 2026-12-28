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
OUTPUT_ROOT="${AMP_AUREIN_CONTROLS_OUTPUT_ROOT:-$ROOT/outputs/aurein_generation_controls_seed42_51_20261212}"
if [[ "$COMMAND" == test ]]; then
  bash -n "$0"
  exec python -m unittest single_agent.tests.test_aurein_generation_controls -v
fi
exec python -u -m experiments.aurein_generation.comparisons "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
