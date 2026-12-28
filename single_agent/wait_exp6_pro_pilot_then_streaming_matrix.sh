#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
PRO_PILOT_ROOT="${AMP_EXP6_DEEPSEEK_V4_PRO_PILOT_ROOT:-$ROOT/outputs/model_comparison/deepseek_v4_pro_streaming_pilot_20261114}"
PILOT_REPORT="$PRO_PILOT_ROOT/C6_seed42_deepseek-ai_DeepSeek-V4-Pro/run-report.json"
PILOT_PID="${AMP_EXP6_PRO_PILOT_PID:-3150252}"

report_status() {
  "$PYTHON" - "$PILOT_REPORT" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
try:
    print(json.loads(path.read_text(encoding="utf-8")).get("status", "UNKNOWN"))
except (OSError, json.JSONDecodeError):
    print("UNKNOWN")
PY
}

echo "Waiting for Pro seed42 streaming pilot: $PILOT_REPORT (PID $PILOT_PID)"

while true; do
  status="$(report_status)"
  case "$status" in
    COMPLETED)
      if ! "$PYTHON" - "$PILOT_REPORT" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))
expected = {
    "status": "COMPLETED",
    "model": "deepseek-ai/DeepSeek-V4-Pro",
    "seed": 42,
    "stream": True,
}
for key, value in expected.items():
    if report.get(key) != value:
        raise SystemExit(f"Pro pilot gate failed: {key}={report.get(key)!r}, expected {value!r}")
if not report.get("final_state_fingerprint"):
    raise SystemExit("Pro pilot gate failed: missing final state fingerprint")
state_path = path.parent / "final-state.json"
if not state_path.is_file():
    raise SystemExit(f"Pro pilot gate failed: missing checkpoint {state_path}")
PY
      then
        exit 3
      fi
      echo "Pro streaming pilot passed; starting the 42-cell matrix."
      exec bash "$ROOT/single_agent/run_exp6_deepseek_v4_streaming_matrix.sh"
      ;;
    FAILED)
      echo "Pro streaming pilot failed; matrix was not started." >&2
      "$PYTHON" - "$PILOT_REPORT" >&2 <<'PY'
import json
import pathlib
import sys

report = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(report.get("error", "No error detail recorded."))
PY
      exit 3
      ;;
    STARTED)
      pilot_command="$(ps -p "$PILOT_PID" -o args= 2>/dev/null || true)"
      if [[ "$pilot_command" != *"single_agent.exp6_benchmark"* || \
            "$pilot_command" != *"deepseek-ai/DeepSeek-V4-Pro"* ]]; then
        echo "Pro pilot process $PILOT_PID is no longer running while its report remains STARTED; matrix was not started." >&2
        exit 4
      fi
      sleep 60
      ;;
    *)
      echo "Unrecognized Pro pilot report status: $status; matrix was not started." >&2
      exit 4
      ;;
  esac
done
