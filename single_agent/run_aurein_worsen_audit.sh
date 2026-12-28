#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/aurein_generation/assets/generation"
export AMP_JIAYIFILTER_ROOT="$ROOT/extra_data/aurein"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
exec python -u -m experiments.aurein_generation.worsen_audit "$@"
