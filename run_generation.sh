#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$SCRIPT_DIR/scripts/runtime.sh"
amp_activate_environment

case "$COMMAND" in
  generate|batch-generate|smoke-api) amp_load_project_env ;;
esac

case "$COMMAND" in
  setup) python -m pip install -r requirements-generation.txt ;;
  test)
    bash -n run_generation.sh
    python -m unittest discover -s generation/tests -v
    ;;
  validate)
    python -m generation.validator validate-registry
    python -m generation.cli plan generation/examples/request.all-types.json
    ;;
  plan|generate|batch-generate|combine-selected|extend-selected|smoke-api)
    python -m generation.cli "$COMMAND" "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./run_generation.sh {setup|test|validate|plan|generate|batch-generate|combine-selected|extend-selected|smoke-api} [arguments]"
    ;;
  *) echo "Unknown command: $COMMAND" >&2; exit 2 ;;
esac
