#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export AMP_EXP6_QWEN35_OUTPUT_ROOT="$ROOT/outputs/model_comparison/qwen35_50x150_seed42_44_alias_norm_v1"
export AMP_EXP6_QWEN35_NORMALIZE_PAYLOAD_ALIASES=1
exec "$ROOT/single_agent/run_exp6_qwen35.sh"
