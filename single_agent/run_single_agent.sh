#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
COMMAND="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
source "$PROJECT_ROOT/scripts/runtime.sh"
amp_activate_environment
export PYTHONUNBUFFERED=1
case "$COMMAND" in
  plan|run|proposal-benchmark|proposal-ablation) amp_load_project_env ;;
esac

case "$COMMAND" in
  test)
    bash -n single_agent/run_single_agent.sh
    bash -n single_agent/run_case_recall.sh
    bash -n single_agent/run_case_autonomous_recall.sh
    bash -n single_agent/run_proposal_benchmark.sh
    bash -n single_agent/run_ablation.sh
    python -m compileall -q single_agent
    python -m unittest discover -s single_agent/tests -v
    ;;
  validate)
    python -m single_agent.cli validate-state "${1:-single_agent/examples/toy_state.json}"
    ;;
  requalify)
    python -m single_agent.cli requalify-state "$@"
    ;;
  case-prepare)
    python -m single_agent.case_recall prepare "$@"
    ;;
  case-fill)
    python -m single_agent.case_recall fill "$@"
    ;;
  case-report)
    python -m single_agent.case_recall report "$@"
    ;;
  screening-assets)
    python -m single_agent.cli validate-screening-assets
    ;;
  policy)
    python -m single_agent.cli policy "${1:-single_agent/examples/toy_state.json}" "${@:2}"
    ;;
  proposal-metrics)
    python -m single_agent.proposal_metrics "$@"
    ;;
  proposal-ablation-report)
    python -m single_agent.ablation_benchmark report "$@"
    ;;
  plan|run)
    python -m single_agent.cli "$COMMAND" "$@"
    ;;
  proposal-benchmark)
    python -m single_agent.proposal_benchmark "$@"
    ;;
  proposal-ablation)
    python -m single_agent.ablation_benchmark "$@"
    ;;
  help|--help|-h)
    echo "Usage: ./single_agent/run_single_agent.sh {test|validate|requalify|case-prepare|case-fill|case-report|proposal-benchmark|proposal-ablation|proposal-ablation-report|proposal-metrics|screening-assets|policy|plan|run} [arguments]"
    ;;
  *)
    echo "Unknown command: $COMMAND" >&2
    exit 2
    ;;
esac
