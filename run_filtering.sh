#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$SCRIPT_DIR/scripts/runtime.sh"
amp_activate_environment

case "$COMMAND" in
  test)
    bash -n run_filtering.sh
    python -m compileall -q filtering
    python -m unittest discover -s filtering/tests -v
    ;;
  validate)
    python -m filtering.cli validate-assets
    ;;
  screen)
    python -m filtering.cli screen "$@"
    ;;
  setup)
    python -m filtering.setup_assets "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./run_filtering.sh {setup|test|validate|screen} [arguments]"
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
