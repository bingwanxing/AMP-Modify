#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COMMAND="${1:-status}"
if [[ $# -gt 0 ]]; then shift; fi
export AMP_QUERY_OUTPUT_ROOT="${AMP_AUREIN_QUERY_OUTPUT_ROOT:-$ROOT/outputs/aurein_query_budget_seed42_44_20261212}"
exec "$ROOT/single_agent/run_query_budget.sh" "$COMMAND" --dataset aurein "$@"
