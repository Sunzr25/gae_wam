#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
SCOPE="${ROBOTWIN_DOWNLOAD_SCOPE:-minimum}"
LOG_FILE="${ROBOTWIN_DOWNLOAD_LOG:-${REPO_ROOT}/artifacts/downloads/robotwin2_day10_${SCOPE}.log}"

mkdir -p "$(dirname "${LOG_FILE}")"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "[robotwin-day10] scope=${SCOPE}"
echo "[robotwin-day10] log=${LOG_FILE}"
cd "${REPO_ROOT}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" scripts/setup/prepare_robotwin2_day10_assets.py \
  --scope "${SCOPE}" "$@"


bash scripts/setup/run_robotwin2_day10_gate.sh --gate base || true
