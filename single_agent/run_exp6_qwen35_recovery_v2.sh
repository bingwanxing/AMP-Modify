#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
BASE_ROOT="$ROOT/outputs/model_comparison/qwen35_50x150_seed42_44_alias_norm_v1"
RECOVERY_ROOT="$ROOT/outputs/model_comparison/qwen35_50x150_seed42_44_recovery_v2"

[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
[[ -d "$BASE_ROOT" ]] || { echo "Missing base experiment: $BASE_ROOT" >&2; exit 2; }
if ! "$PYTHON" - "$BASE_ROOT" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
started = [p for p in root.glob("*_Qwen_Qwen3.5-27B/run-report.json")
           if json.loads(p.read_text(encoding="utf-8")).get("status") == "STARTED"]
if started:
    print(f"Base 27B runs are still active: {len(started)}", file=sys.stderr)
    raise SystemExit(1)
PY
then
  exit 2
fi

export AMP_EXP6_QWEN35_OUTPUT_ROOT="$RECOVERY_ROOT"
export AMP_EXP6_QWEN35_NORMALIZE_PAYLOAD_ALIASES=1
export AMP_EXP6_QWEN_ALIAS_VERSION=v2
export AMP_EXP6_QWEN35_MODELS=both
export AMP_EXP6_QWEN35_RETRY_FROM_ROOT="$BASE_ROOT"
export AMP_EXP6_QWEN35_RETRY_FAILURES=PROVIDER_OVERLOAD,SCHEMA_REJECTION
export AMP_EXP6_REQUEST_SLOTS=2
export AMP_EXP6_REQUEST_INTERVAL_SECONDS=10
export AMP_EXP6_HTTP_RETRY_LIMIT=2
"$ROOT/single_agent/run_exp6_qwen35.sh"

"$PYTHON" -m single_agent.exp6_benchmark \
  --output-root "$BASE_ROOT" summarize --profile qwen35 \
  --recovery-root "$RECOVERY_ROOT" --recovery-mode provider-overload-and-schema \
  --output-dir "$BASE_ROOT/analysis_recovered_v2"
