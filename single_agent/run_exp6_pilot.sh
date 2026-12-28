#!/usr/bin/env bash
# Pilot-only: source the isolated SiliconFlow credentials, never .env.local.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
cd "$ROOT"
[[ -f .env.siliconflow.local ]] || { echo "Missing .env.siliconflow.local" >&2; exit 2; }
set -a
# shellcheck disable=SC1091
source .env.siliconflow.local
set +a
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing SiliconFlow API key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://api.siliconflow.cn/v1" ]] || {
  echo "Unexpected API endpoint; pilot requires https://api.siliconflow.cn/v1" >&2
  exit 2
}
"$PYTHON" -m single_agent.cli validate-screening-assets > /dev/null
"$PYTHON" -m single_agent.exp6_pilot "$@"
