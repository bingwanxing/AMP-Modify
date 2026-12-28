#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$SCRIPT_DIR/scripts/runtime.sh"
amp_activate_environment

case "$COMMAND" in
  test)
    bash -n run_agent_tools.sh
    python -m compileall -q agent_tools
    python -m unittest discover -s agent_tools/tests -v
    ;;
  list)
    python -m agent_tools list
    ;;
  call)
    amp_load_project_env
    python -m agent_tools call "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./run_agent_tools.sh {test|list|call} [arguments]"
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
