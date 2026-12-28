#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$SCRIPT_DIR/scripts/runtime.sh"
amp_activate_environment

case "$COMMAND" in
  check-env)
    python -c 'import rdkit; print(rdkit.__version__)'
    ;;
  validate-templates)
    python -m smiles.cli validate-templates
    ;;
  test)
    bash -n run_smiles.sh
    python -m unittest discover -s smiles/tests -v
    ;;
  compile)
    python -m smiles.cli compile "$@"
    ;;
  export-smi)
    python -m smiles.cli export-smi "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./run_smiles.sh {check-env|validate-templates|test|compile|export-smi} [arguments]"
    echo "compile accepts candidates with one operation or 2-8 normalized operations."
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
