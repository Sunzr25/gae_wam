#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../common.sh
source "${REPO_ROOT}/scripts/common.sh"
# shellcheck source=../flux2/target3d_job_common.sh
source "${REPO_ROOT}/scripts/flux2/target3d_job_common.sh"
target3d_init "${REPO_ROOT}"

BASE_PYTHON="${BASE_PYTHON:-/opt/conda/bin/python}"
TARGET3D_VENV="${TARGET3D_VENV:-$(cd "${REPO_ROOT}/.." && pwd)/.target3d_venv}"
TARGET3D_SETUP_INSTALL="${TARGET3D_SETUP_INSTALL:-false}"
LOCK_FILE="${LOCK_FILE:-${SCRIPT_DIR}/requirements-target3d-no-torch.lock}"
LIBERO_SRC="${LIBERO_SRC:-$(dirname "${FLUX2_SRC}")/LIBERO}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$(cd "${REPO_ROOT}/.." && pwd)/.libero_target3d}"
TARGET3D_ENV_REPORT="${TARGET3D_ENV_REPORT:-}"
export LIBERO_CONFIG_PATH

if [ ! -x "${BASE_PYTHON}" ]; then
  echo "[target3d-env:error] BASE_PYTHON is not executable: ${BASE_PYTHON}" >&2
  exit 2
fi
if grep -Eiq '^[[:space:]]*(torch|torchvision)([=<>!~ ]|$)' "${LOCK_FILE}"; then
  echo "[target3d-env:error] Lock file must not contain torch or torchvision: ${LOCK_FILE}" >&2
  exit 2
fi

"${BASE_PYTHON}" - <<'PY'
import pathlib
import torch
import torchvision

print(
    "[target3d-env:base] "
    f"torch={torch.__version__} origin={pathlib.Path(torch.__file__).resolve()} "
    f"torchvision={torchvision.__version__}"
)
PY

if [ ! -x "${TARGET3D_VENV}/bin/python" ]; then
  if ! target3d_is_true "${TARGET3D_SETUP_INSTALL}"; then
    echo "[target3d-env:error] Dedicated venv is absent: ${TARGET3D_VENV}" >&2
    echo "Re-run with TARGET3D_SETUP_INSTALL=true to create it non-destructively." >&2
    exit 2
  fi
  if [ -e "${TARGET3D_VENV}" ]; then
    echo "[target3d-env:error] Refusing to overwrite non-venv path: ${TARGET3D_VENV}" >&2
    exit 2
  fi
  "${BASE_PYTHON}" -m venv --system-site-packages "${TARGET3D_VENV}"
  echo "[target3d-env:create] ${TARGET3D_VENV}"
fi

VENV_PYTHON="${TARGET3D_VENV}/bin/python"
if ! grep -Eiq '^include-system-site-packages[[:space:]]*=[[:space:]]*true' \
  "${TARGET3D_VENV}/pyvenv.cfg"; then
  echo "[target3d-env:error] Existing venv does not enable system-site-packages: ${TARGET3D_VENV}" >&2
  echo "It will not be modified or replaced automatically." >&2
  exit 2
fi

"${VENV_PYTHON}" - "${TARGET3D_VENV}" <<'PY'
import pathlib
import sys
import torch
import torchvision

venv = pathlib.Path(sys.argv[1]).resolve()
origins = (pathlib.Path(torch.__file__).resolve(), pathlib.Path(torchvision.__file__).resolve())
if any(venv in origin.parents for origin in origins):
    raise SystemExit(
        "[target3d-env:error] torch/torchvision are installed inside the dedicated venv; "
        "refusing to continue because system-site torch must be reused."
    )
print(
    "[target3d-env:torch] "
    f"torch={torch.__version__} origin={origins[0]} "
    f"torchvision={torchvision.__version__} origin={origins[1]}"
)
PY

if target3d_is_true "${TARGET3D_SETUP_INSTALL}"; then
  echo "[target3d-env:install] Installing locked non-torch packages with --no-deps."
  "${VENV_PYTHON}" -m pip install --no-deps --requirement "${LOCK_FILE}"
  if [ ! -f "${LIBERO_SRC}/setup.py" ] && [ ! -f "${LIBERO_SRC}/pyproject.toml" ]; then
    echo "[target3d-env:error] LIBERO source is not installable: ${LIBERO_SRC}" >&2
    exit 2
  fi
  "${VENV_PYTHON}" -m pip install --no-deps --editable "${LIBERO_SRC}"
else
  echo "[target3d-env:audit-only] No package was installed or modified."
fi

if [ ! -f "${LIBERO_CONFIG_PATH}/config.yaml" ]; then
  if ! target3d_is_true "${TARGET3D_SETUP_INSTALL}"; then
    echo "[target3d-env:error] Non-interactive LIBERO config is absent: ${LIBERO_CONFIG_PATH}/config.yaml" >&2
    echo "Re-run with TARGET3D_SETUP_INSTALL=true to create it without touching ~/.libero." >&2
    exit 2
  fi
  if [ -e "${LIBERO_CONFIG_PATH}" ] && [ ! -d "${LIBERO_CONFIG_PATH}" ]; then
    echo "[target3d-env:error] LIBERO_CONFIG_PATH is not a directory: ${LIBERO_CONFIG_PATH}" >&2
    exit 2
  fi
  mkdir -p "${LIBERO_CONFIG_PATH}"
  "${VENV_PYTHON}" - \
    "${LIBERO_CONFIG_PATH}/config.yaml" \
    "${LIBERO_SRC}/libero/libero" \
    "${DATA_ROOT}" <<'PY'
from pathlib import Path
import sys
import yaml

output = Path(sys.argv[1])
benchmark = Path(sys.argv[2]).resolve()
dataset = Path(sys.argv[3]).resolve()
if output.exists():
    raise SystemExit(f"Refusing to overwrite existing LIBERO config: {output}")
value = {
    "benchmark_root": str(benchmark),
    "bddl_files": str(benchmark / "bddl_files"),
    "init_states": str(benchmark / "init_files"),
    "datasets": str(dataset),
    "assets": str(benchmark / "assets"),
}
output.write_text(yaml.safe_dump(value, sort_keys=True), encoding="utf-8")
print(f"[target3d-env:libero-config] created {output}")
PY
fi
echo "[target3d-env:libero-config] ${LIBERO_CONFIG_PATH}/config.yaml"

AUDIT_ARGS=(
  "${SCRIPT_DIR}/audit_target3d_env.py"
  --repo-root "${REPO_ROOT}"
  --flux2-src "${FLUX2_SRC}"
  --libero-src "${LIBERO_SRC}"
)
if [ -n "${TARGET3D_ENV_REPORT}" ]; then
  AUDIT_ARGS+=(--output "${TARGET3D_ENV_REPORT}")
fi
"${VENV_PYTHON}" "${AUDIT_ARGS[@]}"

echo "[target3d-env:ready] export PYTHON_BIN=${VENV_PYTHON}"
