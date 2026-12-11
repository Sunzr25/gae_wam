#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
LIBERO_PRO_DIR="${LIBERO_PRO_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO}"
LIBERO_PRO_DATA_DIR="${LIBERO_PRO_DATA_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO-data}"
LIBERO_PRO_CONFIG_DIR="${LIBERO_PRO_CONFIG_DIR:-/data/user/mask3dimagewam/.liberopro_imagewam}"

export LIBERO_CONFIG_PATH="${LIBERO_PRO_CONFIG_DIR}"
export PYTHONPATH="${REPO_ROOT}:${LIBERO_PRO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

imagewam_run "${PYTHON_BIN}" "${SCRIPT_DIR}/prepare_libero_pro_environment_axis.py" \
  --official-repo "${LIBERO_PRO_DIR}" \
  --package-root "${LIBERO_PRO_DIR}/liberopro/liberopro" \
  --data-root "${LIBERO_PRO_DATA_DIR}" \
  --workers "${WORKERS:-8}" \
  --num-inits "${NUM_INITS:-50}" \
  --seed "${ENVIRONMENT_SEED:-10000}" \
  "$@"
