#!/usr/bin/env bash
# Two independent GPU workers; aggregate only after both exit successfully.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${AMP_C7_NEUTRAL_ROOT:-$ROOT/outputs/negative_case_c7/neutral_50x150_seed42_44}"
source "$ROOT/scripts/runtime.sh"
amp_activate_environment
PYTHON="${AMP_REVIEWER_PYTHON:-$CONDA_PREFIX/bin/python}"
mkdir -p "$OUTPUT_ROOT"
AMP_C7_RUN_IDS="1 3" AMP_JIAYIFILTER_DEVICE=cuda:0 \
  bash "$ROOT/single_agent/run_c7_neutral_repro.sh" > "$OUTPUT_ROOT/worker-gpu0.log" 2>&1 &
gpu0=$!
AMP_C7_RUN_IDS=2 AMP_JIAYIFILTER_DEVICE=cuda:1 \
  bash "$ROOT/single_agent/run_c7_neutral_repro.sh" > "$OUTPUT_ROOT/worker-gpu1.log" 2>&1 &
gpu1=$!
status=0
wait "$gpu0" || status=1
wait "$gpu1" || status=1
if (( status == 0 )); then
  cd "$ROOT"
  "$PYTHON" -m single_agent.c7_neutral_analysis --repro-root "$OUTPUT_ROOT" \
    --output "$OUTPUT_ROOT/../neutral_50x150_seed42_44_final_analysis"
else
  echo "C7 run failed; see $OUTPUT_ROOT/worker-gpu*.log" >&2
fi
exit "$status"
