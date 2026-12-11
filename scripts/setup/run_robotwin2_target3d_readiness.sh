#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
ROBOTWIN_PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
PYTHON_BIN="${PREFLIGHT_PYTHON:-${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-${PYTHON_BIN}}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${ROBOTWIN_PREP_ROOT}/robotwin_native_target_masks_clean_v1}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${ROBOTWIN_PREP_ROOT}/robotwin_target_geometry_clean_v1}"
ROBOTWIN_READINESS_REPORT="${ROBOTWIN_READINESS_REPORT:-${REPO_ROOT}/artifacts/readiness/robotwin2_target3d_latest.json}"

read -r -a required_gates <<<"${ROBOTWIN_REQUIRED_GATES:-collection pilot training}"
args=(
  --require "${required_gates[@]}"
  --robotwin-root "${ROBOTWIN_VENDOR_ROOT}"
  --robotwin-python "${ROBOTWIN_PYTHON}"
  --dataset-root "${ROBOTWIN_ROOT}"
  --pilot-mask-root "${ROBOTWIN_PREP_ROOT}"
  --training-mask-store "${MASK_SIDECAR_DIR}"
  --geometry-store "${GEOMETRY_SIDECAR_DIR}"
  --output-json "${ROBOTWIN_READINESS_REPORT}"
)
if [[ "${ALLOW_SAM3_TRAINING_MASK:-false}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  args+=(--allow-sam3-training-mask)
fi

echo "[robotwin-readiness] require=${required_gates[*]} report=${ROBOTWIN_READINESS_REPORT}"
cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py "${args[@]}" "$@"

