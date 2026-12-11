#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"

SOURCE_RUN_ID="libero-imagewam-512-20260728-134555"
RESUME_STATE="${REPO_ROOT}/runs/libero_flux2_klein_4b_base_imagewam/${SOURCE_RUN_ID}/checkpoints/state/step_018000"

if [ ! -f "${RESUME_STATE}/trainer_state.json" ]; then
  echo "Complete LIBERO resume state is missing: ${RESUME_STATE}" >&2
  exit 2
fi


export RUN_ID="${RUN_ID:-libero-imagewam-512-resume18000-$(date +%Y%m%d-%H%M%S)}"

echo "[resume] source=${RESUME_STATE}"
echo "[resume] destination_run_id=${RUN_ID}"

exec bash "${SCRIPT_DIR}/run_train_flux2_libero_8gpu_starflow.sh" \
  "resume=${RESUME_STATE}" \
  "$@"
