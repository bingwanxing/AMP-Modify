#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
COMMAND="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
OUTPUT_ROOT="${AMP_EXTRA11_BASELINES_ROOT:-$ROOT/outputs/extra11_baselines_seed42_44_20261206}"
SOURCE_ROOT="${AMP_EXTRA11_FEEDBACK_ROOT:-$ROOT/outputs/extra11_feedback_seed42_44_20261206}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
case "$COMMAND" in
  prepare|run) amp_load_project_env ;;
  status|report) ;;
  concise)
    exec python -m experiments.extra11.concise_report --input-root "$OUTPUT_ROOT" "$@"
    ;;
  test)
    bash -n "$0"
    exec python -m unittest single_agent.tests.test_extra11_parallel single_agent.tests.test_extra11_baselines -v
    ;;
  *) echo "Usage: $0 {prepare|run|status|report|concise|test} [--parallel 11]" >&2; exit 2 ;;
esac
exec python -u -m experiments.extra11.baselines "$COMMAND" --output-root "$OUTPUT_ROOT" --source "$SOURCE_ROOT" "$@"
