#!/usr/bin/env bash
# Shared local runtime. Source this file, then call amp_activate_environment.
AMP_PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

amp_activate_environment() {
  # Conda's base Qt hooks reference unset variables during activation.
  local restore_nounset=0
  if [[ $- == *u* ]]; then restore_nounset=1; set +u; fi
  if [[ -n "${AMP_CONDA_SH:-}" ]]; then
    source "$AMP_CONDA_SH"
  elif ! command -v conda >/dev/null 2>&1; then
    echo "Conda is unavailable; set AMP_CONDA_SH to conda.sh" >&2
    return 2
  fi
  if ! declare -F conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  fi
  conda activate "${AMP_CONDA_ENV:-ampmodify}"
  if (( restore_nounset )); then set -u; fi
  export TOKENIZERS_PARALLELISM=false
  export AMP_PLANNER_TRANSPORT="${AMP_PLANNER_TRANSPORT:-direct}"
  export AMP_GENERATION_TRANSPORT="${AMP_GENERATION_TRANSPORT:-direct}"
  cd "$AMP_PROJECT_ROOT"
}

amp_load_project_env() {
  local env_file="${AMP_ENV_FILE:-$AMP_PROJECT_ROOT/.env.local}"
  if [[ -f "$env_file" ]]; then
    set -a
    source "$env_file"
    set +a
  elif [[ -n "${AMP_ENV_FILE:-}" ]]; then
    echo "Environment file not found: $env_file" >&2
    return 2
  fi
}
