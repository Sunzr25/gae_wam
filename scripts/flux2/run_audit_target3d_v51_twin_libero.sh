#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
STEPS="${STEPS:-500}"
BASE_RUN_ID="${BASE_RUN_ID:-target3d-v51-matched-twin500-libero-seed42-r1}"
METHOD_RUN_ID="${METHOD_RUN_ID:-target3d-v51-residual-joint-twin500-libero-seed42-r1}"
BASE_RUN_DIR="${BASE_RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/${BASE_RUN_ID}}"
METHOD_RUN_DIR="${METHOD_RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/${METHOD_RUN_ID}}"
STEP_TAG="step_$(printf '%06d' "${STEPS}").pt"
REPORT_DIR="${REPORT_DIR:-${METHOD_RUN_DIR}/audits/v51_twin}"

for required in \
  "${BASE_RUN_DIR}/checkpoints/weights/${STEP_TAG}" \
  "${METHOD_RUN_DIR}/checkpoints/weights/${STEP_TAG}" \
  "${BASE_RUN_DIR}/launcher.log" \
  "${METHOD_RUN_DIR}/launcher.log"; do
  if [[ ! -f "${required}" ]]; then
    echo "[v51-twin:error] missing file: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${REPORT_DIR}"
cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v51_checkpoint.py \
    --base "${BASE_RUN_DIR}/checkpoints/weights/${STEP_TAG}" \
    --proof "${METHOD_RUN_DIR}/checkpoints/weights/${STEP_TAG}" \
    --output "${REPORT_DIR}/exact_base_update_hash.json"

echo "[v51-twin] exact base-update hash PASS: ${REPORT_DIR}/exact_base_update_hash.json"
