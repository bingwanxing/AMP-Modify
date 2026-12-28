#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$SCRIPT_DIR/scripts/runtime.sh"
amp_activate_environment

case "$COMMAND" in
  build)
    python -m knowledge.cli build "$@"
    ;;
  validate)
    python -m knowledge.cli validate "$@"
    ;;
  test)
    bash -n run_knowledge.sh
    python -m unittest discover -s knowledge/tests -v
    python -m unittest discover -s generation/tests -p 'test_evidence_pipeline.py' -v
    ;;
  query)
    python -m knowledge.cli query "$@"
    ;;
  evaluate)
    python -m knowledge.cli evaluate "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./run_knowledge.sh {build|validate|test|query|evaluate} [arguments]"
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
