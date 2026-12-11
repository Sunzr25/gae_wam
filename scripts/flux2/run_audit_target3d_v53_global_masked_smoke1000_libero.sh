#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
RUN_ID="${RUN_ID:-target3d-v53-global-masked-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v53-global-masked-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v53-audit:error] RUN_ID violates the controlled V5.3 naming contract: ${RUN_ID}" >&2
  exit 2
fi
if [[ -n "${EXPECTED_STEPS:-}" && "${EXPECTED_STEPS}" != "1000" ]]; then
  echo "[v53-audit:error] EXPECTED_STEPS is fixed at 1000, got ${EXPECTED_STEPS}" >&2
  exit 2
fi
export EXPECTED_STEPS=1000
export RUN_ID
RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CONFIG_PATH="${RUN_DIR}/config.yaml"
REFERENCE_CONFIG="${OUTPUT_ROOT}/target3d/libero/target3d-v52-conditional-minus-null-smoke1000-libero-seed42-r1/config.yaml"
CANONICAL_REPORT_DIR="${RUN_DIR}/audits/v53"
if [[ -n "${TARGET3D_AUDIT_REPORT_DIR:-}" ]]; then
  REPORT_DIR="$(realpath -m "${TARGET3D_AUDIT_REPORT_DIR}")"
  PIPELINE_ATTEMPT_ROOT="$(realpath -m "${CANONICAL_REPORT_DIR}/pipeline_attempts")"
  case "${REPORT_DIR}" in
    "${PIPELINE_ATTEMPT_ROOT}"/*) ;;
    *)
      echo "[v53-audit:error] pipeline report override must be inside ${PIPELINE_ATTEMPT_ROOT}" >&2
      exit 2
      ;;
  esac
else
  REPORT_DIR="${CANONICAL_REPORT_DIR}"
fi
export REPORT_DIR
CANONICAL_BASE_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
CANONICAL_PROOF_CKPT="${RUN_DIR}/checkpoints/weights/step_001000.pt"

if [[ "$#" -ne 0 ]]; then
  echo "[v53-audit:error] this controlled audit accepts no positional overrides." >&2
  exit 2
fi
for required in "${CONFIG_PATH}" "${REFERENCE_CONFIG}" "${CANONICAL_BASE_CKPT}" "${CANONICAL_PROOF_CKPT}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[v53-audit:error] missing file: ${required}" >&2
    exit 2
  fi
done
for contract in \
  target_action_conditional_minus_null_enabled \
  target_action_detach_target_condition \
  target_action_global_masked_mean_enabled; do
  if ! grep -Eq "^[[:space:]]+${contract}:[[:space:]]+true[[:space:]]*$" "${CONFIG_PATH}"; then
    echo "[v53-audit:error] resolved config does not enable ${contract}" >&2
    exit 2
  fi
done

export BASE_CKPT="${CANONICAL_BASE_CKPT}"
export PROOF_CKPT="${CANONICAL_PROOF_CKPT}"
export RUN_DIR
set +e
bash "${SCRIPT_DIR}/run_audit_target3d_v51_residual_libero.sh" \
  --require-conditional-minus-null \
  --require-detached-target-condition \
  --require-global-masked-mean
MECHANISM_RC=$?

cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${PYTHON_BIN}" scripts/analysis/audit_target3d_v53_config.py \
    --reference "${REFERENCE_CONFIG}" \
    --candidate "${CONFIG_PATH}" \
    --output "${REPORT_DIR}/config_single_variable.json"
CONFIG_RC=$?
set -e

if [[ "${MECHANISM_RC}" -ne 0 || "${CONFIG_RC}" -ne 0 ]]; then
  echo "[v53-audit] NO_GO mechanism_rc=${MECHANISM_RC} config_rc=${CONFIG_RC} reports=${REPORT_DIR}" >&2
  exit 2
fi
echo "[v53-audit] PASS reports=${REPORT_DIR}"
