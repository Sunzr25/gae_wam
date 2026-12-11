#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
RUN_ID="${RUN_ID:-target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v54-geometry-contrast-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v54-audit:error] invalid controlled RUN_ID=${RUN_ID}" >&2
  exit 2
fi
if [[ "$#" -ne 0 ]]; then
  echo "[v54-audit:error] positional overrides are not accepted." >&2
  exit 2
fi

RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CONFIG_PATH="${RUN_DIR}/config.yaml"
REFERENCE_CONFIG="${OUTPUT_ROOT}/target3d/libero/target3d-v53-global-masked-smoke1000-libero-seed42-r1/config.yaml"
BASE_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
TARGET_COMPONENT_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-joint-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
PROOF_CKPT="${RUN_DIR}/checkpoints/weights/step_001000.pt"
TEACHER_SET_CHAMFER_MAX_M="${V54_TEACHER_SET_CHAMFER_MAX_M:-0.045}"
CANONICAL_REPORT_DIR="${RUN_DIR}/audits/v54"
if [[ -n "${TARGET3D_AUDIT_REPORT_DIR:-}" ]]; then
  REPORT_DIR="$(realpath -m "${TARGET3D_AUDIT_REPORT_DIR}")"
  ATTEMPT_ROOT="$(realpath -m "${CANONICAL_REPORT_DIR}/pipeline_attempts")"
  case "${REPORT_DIR}" in
    "${ATTEMPT_ROOT}"/*) ;;
    *)
      echo "[v54-audit:error] report override must be inside ${ATTEMPT_ROOT}" >&2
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
    echo "[v54-audit:error] missing or empty file: ${required}" >&2
    exit 2
  fi
done

mkdir -p "${REPORT_DIR}"
export RUN_DIR BASE_CKPT PROOF_CKPT REPORT_DIR EXPECTED_STEPS=1000
set +e
bash "${SCRIPT_DIR}/run_audit_target3d_v51_residual_libero.sh" \
  --require-conditional-minus-null \
  --require-detached-target-condition \
  --require-global-masked-mean \
  --require-geometry-contrast \
  --require-geometry-valid-supervision \
  --require-triangulated-reference \
  --require-teacher-reference-set \
  --teacher-reference-set-chamfer-max-m "${TEACHER_SET_CHAMFER_MAX_M}"
MECHANISM_RC=$?

cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v54_config.py \
    --reference "${REFERENCE_CONFIG}" \
    --candidate "${CONFIG_PATH}" \
    --expected-base-checkpoint "${BASE_CKPT}" \
    --expected-target-checkpoint "${TARGET_COMPONENT_CKPT}" \
    --output "${REPORT_DIR}/config_single_variable.json"
CONFIG_RC=$?
set -e

if [[ "${CONFIG_RC}" -ne 0 ]]; then
  echo "[v54-audit] NO_GO config_contract_failed=true mechanism_rc=${MECHANISM_RC} reports=${REPORT_DIR}" >&2
  exit 2
fi
if [[ "${MECHANISM_RC}" -ne 0 ]]; then
  echo "[v54-audit] NO_GO scientific_gates_failed=true reports=${REPORT_DIR}" >&2
  exit 2
fi
echo "[v54-audit] PASS reports=${REPORT_DIR}"
