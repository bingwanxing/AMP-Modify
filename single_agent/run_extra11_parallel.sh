#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
COMMAND="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
OUTPUT_ROOT="${AMP_EXTRA11_OUTPUT_ROOT:-$ROOT/outputs/extra11_feedback_seed42_44_20261206}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
case "$COMMAND" in
  prepare|run)
    amp_load_project_env
    exec python -u -m experiments.extra11.run "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
    ;;
  status|report)
    exec python -m experiments.extra11.run "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
    ;;
  test)
    bash -n "$0"
    exec python -m unittest single_agent.tests.test_extra11_parallel -v
    ;;
  *) echo "Usage: $0 {prepare|run|status|report|test} [--allow-x6-proxy] [--parallel 11]" >&2; exit 2 ;;
esac
