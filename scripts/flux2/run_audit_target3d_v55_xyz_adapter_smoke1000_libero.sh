#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
RUN_ID="${RUN_ID:-target3d-v55-xyz-adapter-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v55-xyz-adapter-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v55-xyz-audit:error] invalid controlled RUN_ID=${RUN_ID}" >&2
  exit 2
fi
if [[ "$#" -ne 0 ]]; then
  echo "[v55-xyz-audit:error] positional overrides are not accepted." >&2
  exit 2
fi

RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CONFIG_PATH="${RUN_DIR}/config.yaml"
REFERENCE_CONFIG="${OUTPUT_ROOT}/target3d/libero/target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1/config.yaml"
BASE_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
TARGET_COMPONENT_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1/checkpoints/weights/step_001000.pt"
PROOF_CKPT="${RUN_DIR}/checkpoints/weights/step_001000.pt"
TEACHER_SET_CHAMFER_MAX_M="${V55_TEACHER_SET_CHAMFER_MAX_M:-0.045}"
CANONICAL_REPORT_DIR="${RUN_DIR}/audits/v55_xyz_adapter"
if [[ -n "${TARGET3D_AUDIT_REPORT_DIR:-}" ]]; then
  REPORT_DIR="$(realpath -m "${TARGET3D_AUDIT_REPORT_DIR}")"
  ATTEMPT_ROOT="$(realpath -m "${CANONICAL_REPORT_DIR}/pipeline_attempts")"
  case "${REPORT_DIR}" in
    "${ATTEMPT_ROOT}"/*) ;;
    *)
      echo "[v55-xyz-audit:error] report override must be inside ${ATTEMPT_ROOT}" >&2
      exit 2
      ;;
  esac
else
  REPORT_DIR="${CANONICAL_REPORT_DIR}"
fi

for required in \
  "${RUN_DIR}/launcher.log" \
  "${CONFIG_PATH}" \
  "${REFERENCE_CONFIG}" \
  "${BASE_CKPT}" \
  "${TARGET_COMPONENT_CKPT}" \
  "${PROOF_CKPT}"; do
  if [[ ! -s "${required}" ]]; then
    echo "[v55-xyz-audit:error] missing or empty file: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${REPORT_DIR}"
cd "${REPO_ROOT}"
set +e
PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v51_run.py \
    "${RUN_DIR}/launcher.log" \
    --expected-steps 1000 \
    --require-xyz-late-adapter \
    --require-detached-target-condition \
    --require-global-weighted-mean \
    --require-wrong-branch-stop-gradient \
    --require-local-reference-training \
    --require-geometry-valid-supervision \
    --require-triangulated-reference \
    --require-teacher-reference-set \
    --teacher-reference-set-chamfer-max-m "${TEACHER_SET_CHAMFER_MAX_M}" \
    --output "${REPORT_DIR}/training_gates.json" \
    --strict
TRAINING_RC=$?

PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v55_checkpoint.py \
    --base "${BASE_CKPT}" \
    --proof "${PROOF_CKPT}" \
    --output "${REPORT_DIR}/frozen_base_hash.json"
CHECKPOINT_RC=$?

PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v55_config.py \
    --reference "${REFERENCE_CONFIG}" \
    --candidate "${CONFIG_PATH}" \
    --expected-base-checkpoint "${BASE_CKPT}" \
    --expected-target-checkpoint "${TARGET_COMPONENT_CKPT}" \
    --output "${REPORT_DIR}/config_single_variable.json"
CONFIG_RC=$?
set -e

if [[ "${CHECKPOINT_RC}" -ne 0 || "${CONFIG_RC}" -ne 0 ]]; then
  echo "[v55-xyz-audit] NO_GO integrity_failed=true training_rc=${TRAINING_RC} checkpoint_rc=${CHECKPOINT_RC} config_rc=${CONFIG_RC} reports=${REPORT_DIR}" >&2
  exit 2
fi
if [[ "${TRAINING_RC}" -ne 0 ]]; then
  echo "[v55-xyz-audit] NO_GO scientific_gates_failed=true reports=${REPORT_DIR}" >&2
  exit 2
fi
echo "[v55-xyz-audit] PASS reports=${REPORT_DIR}"

