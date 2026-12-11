#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
RUN_ID="${RUN_ID:-target3d-v51-residual-smoke500-libero-seed42-r1}"
EXPECTED_STEPS="${EXPECTED_STEPS:-500}"
RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/${RUN_ID}}"
BASE_CKPT="${BASE_CKPT:-${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt}"
PROOF_CKPT="${PROOF_CKPT:-${RUN_DIR}/checkpoints/weights/step_$(printf '%06d' "${EXPECTED_STEPS}").pt}"
REPORT_DIR="${REPORT_DIR:-${RUN_DIR}/audits/v51}"

for required in "${RUN_DIR}/launcher.log" "${BASE_CKPT}" "${PROOF_CKPT}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[v51-audit:error] missing file: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${REPORT_DIR}"
cd "${REPO_ROOT}"
set +e
PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v51_run.py \
    "${RUN_DIR}/launcher.log" \
    --expected-steps "${EXPECTED_STEPS}" \
    --output "${REPORT_DIR}/training_gates.json" \
    --strict \
    "$@"
TRAINING_AUDIT_RC=$?

PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v51_checkpoint.py \
    --base "${BASE_CKPT}" \
    --proof "${PROOF_CKPT}" \
    --output "${REPORT_DIR}/frozen_base_hash.json"
CHECKPOINT_AUDIT_RC=$?
set -e

if [[ "${TRAINING_AUDIT_RC}" -ne 0 || "${CHECKPOINT_AUDIT_RC}" -ne 0 ]]; then
  echo "[v51-audit] NO_GO training_rc=${TRAINING_AUDIT_RC} checkpoint_rc=${CHECKPOINT_AUDIT_RC} reports=${REPORT_DIR}" >&2
  exit 2
fi

echo "[v51-audit] PASS reports=${REPORT_DIR}"
