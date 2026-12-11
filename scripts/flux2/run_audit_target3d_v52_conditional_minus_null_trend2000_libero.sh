#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export RUN_ID="${RUN_ID:-target3d-v52-conditional-minus-null-trend2000-libero-seed${SEED:-42}-r1}"
if [[ -n "${EXPECTED_STEPS:-}" && "${EXPECTED_STEPS}" != "2000" ]]; then
  echo "[v52-trend2000-audit:error] EXPECTED_STEPS is fixed at 2000, got ${EXPECTED_STEPS}" >&2
  exit 2
fi
export EXPECTED_STEPS=2000
RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/${RUN_ID}}"
CONFIG_PATH="${RUN_DIR}/config.yaml"
export REPORT_DIR="${REPORT_DIR:-${RUN_DIR}/audits/v52-trend2000}"
CANONICAL_BASE_CKPT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
CANONICAL_PROOF_CKPT="${RUN_DIR}/checkpoints/weights/step_002000.pt"

if [[ -n "${BASE_CKPT:-}" && "${BASE_CKPT}" != "${CANONICAL_BASE_CKPT}" ]]; then
  echo "[v52-trend2000-audit:error] inherited BASE_CKPT violates the proof contract: ${BASE_CKPT}" >&2
  exit 2
fi
if [[ -n "${PROOF_CKPT:-}" && "${PROOF_CKPT}" != "${CANONICAL_PROOF_CKPT}" ]]; then
  echo "[v52-trend2000-audit:error] inherited PROOF_CKPT violates the step-2000 contract: ${PROOF_CKPT}" >&2
  exit 2
fi
export BASE_CKPT="${CANONICAL_BASE_CKPT}"
export PROOF_CKPT="${CANONICAL_PROOF_CKPT}"

if [[ "$#" -ne 0 ]]; then
  echo "[v52-trend2000-audit:error] this controlled audit accepts no positional overrides." >&2
  echo "[v52-trend2000-audit:error] unexpected argument: $1" >&2
  exit 2
fi

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[v52-trend2000-audit:error] missing resolved config: ${CONFIG_PATH}" >&2
  exit 2
fi
for contract in \
  target_action_conditional_minus_null_enabled \
  target_action_detach_target_condition; do
  if ! grep -Eq "^[[:space:]]+${contract}:[[:space:]]+true[[:space:]]*$" "${CONFIG_PATH}"; then
    echo "[v52-trend2000-audit:error] resolved config does not enable ${contract}" >&2
    exit 2
  fi
done

exec bash "${SCRIPT_DIR}/run_audit_target3d_v51_residual_libero.sh" \
  --require-conditional-minus-null \
  --require-detached-target-condition
