#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
amp_load_project_env
export AMP_GENERATION_ASSETS_ROOT="$ROOT/experiments/aurein_generation/assets/generation"
export AMP_JIAYIFILTER_ROOT="$ROOT/extra_data/aurein"
export AMP_AUREIN_PARSIMONY=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

AGENT_OUT="${AMP_AUREIN_PARSIMONY_OUTPUT_ROOT:-$ROOT/outputs/aurein_generation_parsimony_seed42_51_20261214}"
CTRL_OUT="${AMP_AUREIN_PARSIMONY_CONTROLS_ROOT:-$ROOT/outputs/aurein_generation_parsimony_controls_seed42_51_20261214}"

COMMAND="${1:-all}"
if [[ $# -gt 0 ]]; then shift; fi

case "$COMMAND" in
  test)
    bash -n "$0"
    exec python -m unittest single_agent.tests.test_parsimony_and_symmetric_ablation single_agent.tests.test_aurein_generation single_agent.tests.test_aurein_generation_controls -v
    ;;
  all)
    python -u -m experiments.aurein_generation.run all --output-root "$AGENT_OUT" --parallel 10 "$@"
    python -u -m experiments.aurein_generation.comparisons all --output-root "$CTRL_OUT" --source-agent-output "$AGENT_OUT" --parallel 10 "$@"
    python -u -m experiments.aurein_generation.worsen_audit --agent-output "$AGENT_OUT" --controls-output "$CTRL_OUT" --output "$CTRL_OUT/WORSEN_AUDIT.md"
    ;;
  status)
    python -u -m experiments.aurein_generation.run status --output-root "$AGENT_OUT"
    python -u -m experiments.aurein_generation.comparisons status --output-root "$CTRL_OUT"
    ;;
  report)
    python -u -m experiments.aurein_generation.run report --output-root "$AGENT_OUT"
    python -u -m experiments.aurein_generation.comparisons report --output-root "$CTRL_OUT"
    python -u -m experiments.aurein_generation.worsen_audit --agent-output "$AGENT_OUT" --controls-output "$CTRL_OUT" --output "$CTRL_OUT/WORSEN_AUDIT.md"
    ;;
  *)
    echo "Usage: $0 {test|all|status|report}" >&2
    exit 2
    ;;
esac
