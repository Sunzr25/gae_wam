#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero}"
SCREEN_ID="${SCREEN_ID:-libero-geoeffect-screen-s2500-seed42-$(date -u +%Y%m%d_%H%M%S)}"
SCREEN_ROOT="${GEOEFFECT_RUN_ROOT}/${SCREEN_ID}"

export GEOEFFECT_RUN_ROOT SCREEN_ID
bash "${SCRIPT_DIR}/run_libero_geoeffect_screen_8gpu.sh"

SCREEN_ROOT="${SCREEN_ROOT}" \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_screen_8gpu.sh"

cat > "${SCREEN_ROOT}/pipeline_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
screen_root=${SCREEN_ROOT}
teacher_report=${SCREEN_ROOT}/audit/teacher_quality.json
backward_report=${SCREEN_ROOT}/audit/real_batch_backward.json
comparison_report=${SCREEN_ROOT}/evaluation/comparison.json
EOF

echo "[libero-geoeffect-pipeline] complete: ${SCREEN_ROOT}"
