#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
COMMAND="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
OUTPUT_ROOT="${AMP_QUERY_OUTPUT_ROOT:-$ROOT/outputs/query_budget_signal_strict_seed42_44_20261212}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
case "$COMMAND" in
  prepare|preflight|run|all)
    amp_load_project_env
    exec python -u -m experiments.query_budget.run "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
    ;;
  audit|analyze|status)
    exec python -u -m experiments.query_budget.run "$COMMAND" --output-root "$OUTPUT_ROOT" "$@"
    ;;
  test)
    bash -n "$0"
    exec python -m unittest single_agent.tests.test_query_budget -v
    ;;
  *) echo "Usage: $0 {audit|prepare|preflight|run|analyze|status|all|test} [--parallel 2] [--data-root /path/to/model_ready]" >&2; exit 2 ;;
esac
