#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
OUTPUT_ROOT="${AMP_EXP6_SCHEMA_PROBE_ROOT:-$ROOT/outputs/model_comparison/qwen35_schema_probe_20261112_alias_norm_v1}"

cd "$ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -f .env.siliconflow.local ]] || { echo "Missing .env.siliconflow.local" >&2; exit 2; }
set -a
# shellcheck disable=SC1091
source .env.siliconflow.local
set +a
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing SiliconFlow key" >&2; exit 2; }
[[ "${OPENAI_BASE_URL:-}" == "https://api.siliconflow.cn/v1" ]] || {
  echo "Unexpected API endpoint" >&2; exit 2;
}
[[ "${AMP_PLANNER_TRANSPORT:-direct}" == direct ]] || {
  echo "Planner must use direct transport" >&2; exit 2;
}

for stage in initial; do
  for model in Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
    "$PYTHON" -m single_agent.exp6_schema_probe \
      --model "$model" --output-root "$OUTPUT_ROOT" \
      --stage "$stage" --max-attempts 3
  done
done

CREATE_STATE="$ROOT/outputs/model_comparison/qwen35_50x150_seed42_44/C2_seed42_Qwen_Qwen3.5-27B/final-state.json"
[[ -s "$CREATE_STATE" ]] || {
  echo "Missing saved C2 post-retrieval state: $CREATE_STATE" >&2; exit 2;
}
for model in Qwen/Qwen3.5-9B Qwen/Qwen3.5-27B; do
  "$PYTHON" -m single_agent.exp6_schema_probe \
    --model "$model" --output-root "$OUTPUT_ROOT" \
    --stage hypothesis_create --state-source "$CREATE_STATE" --max-attempts 3
done
