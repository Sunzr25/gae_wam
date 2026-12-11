#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_direct_alignment_from_init_30k}"
DIRECT_ID="${DIRECT_ID:-libero-direct-align-no-teacher-s30000-seed42-$(date -u +%Y%m%d_%H%M%S)}"
DIRECT_ROOT="${OUTPUT_ROOT}/${DIRECT_ID}"
export OUTPUT_ROOT DIRECT_ID DIRECT_ROOT

PREFLIGHT_ONLY=false bash "${SCRIPT_DIR}/run_libero_geoeffect_direct_from_init_30k_8gpu.sh"
DIRECT_ROOT="${DIRECT_ROOT}" bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_direct_from_init_8gpu.sh"

cat >"${DIRECT_ROOT}/pipeline_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
direct_root=${DIRECT_ROOT}
comparison=${DIRECT_ROOT}/evaluation/comparison.json
EOF
echo "[libero-direct-align-pipeline] complete root=${DIRECT_ROOT}"

