#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[robotwin-planner:error] Python is not executable: ${PYTHON_BIN}" >&2
  exit 2
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

"${PYTHON_BIN}" scripts/setup/prepare_robotwin2_planner_configs.py \
  --robotwin-root "${ROBOTWIN_ROOT}"

"${PYTHON_BIN}" scripts/setup/audit_robotwin2_planner_readiness.py \
  --robotwin-root "${ROBOTWIN_ROOT}" \
  --python "${PYTHON_BIN}" \
  "$@"

echo "[robotwin-planner:ready] Configs, pinned source, CUDA extensions and both-arm FK passed."
