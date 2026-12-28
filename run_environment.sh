#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
COMMAND="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
source "$ROOT/scripts/runtime.sh"
if [[ "$COMMAND" == setup ]]; then
  if [[ -n "${AMP_CONDA_SH:-}" ]]; then source "$AMP_CONDA_SH"; fi
  conda env update --file "$ROOT/environment.yml" --name "${AMP_CONDA_ENV:-ampmodify}"
fi
amp_activate_environment
case "$COMMAND" in
  setup|check)
    python -m pip check
    python -c 'import sys, rdkit, torch, transformers; print(sys.executable); print("RDKit", rdkit.__version__, "torch", torch.__version__, "transformers", transformers.__version__); print("CUDA", torch.cuda.is_available(), "GPUs", torch.cuda.device_count())'
    ;;
  encoders) python -m filtering.setup_assets --encoders-only "$@" ;;
  test)
    python -m unittest discover -s single_agent/tests -v
    python -m pytest -q generation/tests smiles/tests knowledge/tests filtering/tests agent_tools/tests
    ;;
  smoke) python -m scripts.screening_smoke "$@" ;;
  agent-smoke)
    amp_load_project_env
    python -m scripts.screening_smoke --with-planner --output outputs/runtime_validation/agent-smoke.json "$@"
    ;;
  *) echo "Usage: ./run_environment.sh {setup|check|encoders|test|smoke|agent-smoke}" >&2; exit 2 ;;
esac
