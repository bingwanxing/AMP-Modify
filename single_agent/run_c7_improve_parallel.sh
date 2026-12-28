#!/usr/bin/env bash
# Independent C7 improve runs on two GPUs, with the neutral protocol's budgets.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${AMP_C7_IMPROVE_ROOT:-$ROOT/outputs/negative_case_c7/improve_50x150_seed42_44}"
mkdir -p "$OUTPUT_ROOT"
AMP_C7_OBJECTIVE_DIRECTION=improve AMP_C7_NEUTRAL_ROOT="$OUTPUT_ROOT" \
  AMP_C7_RUN_IDS="1 3" AMP_JIAYIFILTER_DEVICE=cuda:0 \
  bash "$ROOT/single_agent/run_c7_neutral_repro.sh" > "$OUTPUT_ROOT/worker-gpu0.log" 2>&1 &
gpu0=$!
AMP_C7_OBJECTIVE_DIRECTION=improve AMP_C7_NEUTRAL_ROOT="$OUTPUT_ROOT" \
  AMP_C7_RUN_IDS=2 AMP_JIAYIFILTER_DEVICE=cuda:1 \
  bash "$ROOT/single_agent/run_c7_neutral_repro.sh" > "$OUTPUT_ROOT/worker-gpu1.log" 2>&1 &
gpu1=$!
status=0
wait "$gpu0" || status=1
wait "$gpu1" || status=1
if (( status != 0 )); then
  echo "C7 improve run failed; see $OUTPUT_ROOT/worker-gpu*.log" >&2
fi
exit "$status"
