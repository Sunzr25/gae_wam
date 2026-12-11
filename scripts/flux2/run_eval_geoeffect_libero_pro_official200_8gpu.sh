#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_pro_official200_tasks.list}"
export EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-200}"
export PRO_EVAL_ID="${PRO_EVAL_ID:-libero-pro5-geoeffect-v1-$(date -u +%Y%m%d_%H%M%S)}"
export PROTOCOL_NAME="${PROTOCOL_NAME:-LIBERO-Pro five-axis: ImageWAM vs mask-free GeoEffect}"

NUM_INITS=50 bash "${REPO_ROOT}/scripts/setup/prepare_libero_pro_environment_axis.sh" \
  --stage audit

exec bash "${SCRIPT_DIR}/run_eval_geoeffect_libero_pro_8gpu.sh" "$@"
