#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_weight_sweeps}"
STEPS="${STEPS:-2500}"
SEED="${SEED:-42}"
SWEEP_ID="${SWEEP_ID:-libero-geoeffect-lw001-002-005-s${STEPS}-seed${SEED}-$(date -u +%Y%m%d_%H%M%S)}"
SWEEP_ROOT="${GEOEFFECT_RUN_ROOT}/${SWEEP_ID}"

export GEOEFFECT_RUN_ROOT STEPS SEED SWEEP_ID


PREFLIGHT_ONLY=false bash "${SCRIPT_DIR}/run_libero_geoeffect_weight_sweep_8gpu.sh"

SWEEP_ROOT="${SWEEP_ROOT}" STEPS="${STEPS}" \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_weight_sweep_8gpu.sh"

printf 'status=completed\nfinished_at=%s\nsweep_root=%s\ncomparison=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SWEEP_ROOT}" \
  "${SWEEP_ROOT}/evaluation/comparison.json" > "${SWEEP_ROOT}/pipeline_status.txt"
echo "[libero-geoeffect-lw-pipeline] complete: ${SWEEP_ROOT}"
