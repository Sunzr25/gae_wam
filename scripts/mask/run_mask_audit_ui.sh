#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
DEFAULT_FINAL_STORE="${DEFAULT_DATA_ROOT}/libero_sam3_masks_final_8gpu/merged"

export MASK_AUDIT_DATA_ROOT="${MASK_AUDIT_DATA_ROOT:-${DEFAULT_DATA_ROOT}}"
export MASK_AUDIT_DB="${MASK_AUDIT_DB:-${REPO_ROOT}/var/mask_audit/mask_audit.sqlite3}"
export MASK_AUDIT_EXPORT_DIR="${MASK_AUDIT_EXPORT_DIR:-$(dirname "${MASK_AUDIT_DB}")/exports}"
MASK_AUDIT_PORT="${MASK_AUDIT_PORT:-8501}"
PYTHON_BIN="${MASK_AUDIT_PYTHON:-python}"

if [[ ! "${MASK_AUDIT_PORT}" =~ ^[0-9]+$ ]] || (( MASK_AUDIT_PORT < 1 || MASK_AUDIT_PORT > 65535 )); then
  echo "MASK_AUDIT_PORT must be an integer from 1 to 65535." >&2
  exit 2
fi

if [[ -z "${MASK_AUDIT_STORE:-}" ]]; then
  if [[ -f "${DEFAULT_FINAL_STORE}/manifest.json" ]]; then
    export MASK_AUDIT_STORE="${DEFAULT_FINAL_STORE}"
  else
    export MASK_AUDIT_STORE="$("${PYTHON_BIN}" - "${DEFAULT_DATA_ROOT}/libero_sam3_masks_final_8gpu" <<'PY'
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
best = None
for candidate in sorted(root.glob("shard-*")):
    processed = candidate / "processed.npy"
    manifest = candidate / "manifest.json"
    if not processed.exists() or not manifest.exists():
        continue
    try:
        score = int(np.load(processed, mmap_mode="r", allow_pickle=False).sum())
    except (OSError, ValueError):
        continue
    if best is None or score > best[0]:
        best = (score, candidate)
if best is None:
    raise SystemExit(f"No final merged store or readable shard exists under {root}")
print(best[1].resolve())
PY
)"
    echo "Final merged store is not present; previewing incomplete shard: ${MASK_AUDIT_STORE}" >&2
    echo "This shard must not be used as final training data." >&2
  fi
fi

if [[ ! -f "${MASK_AUDIT_STORE}/manifest.json" ]]; then
  echo "Mask store has no manifest.json: ${MASK_AUDIT_STORE}" >&2
  exit 2
fi

if ! "${PYTHON_BIN}" -c 'import streamlit, av, pandas, PIL, numpy' >/dev/null 2>&1; then
  if [[ "${MASK_AUDIT_BOOTSTRAP:-1}" != "1" ]]; then
    echo "UI dependencies are missing. Install tools/mask_audit_ui/requirements.txt or set MASK_AUDIT_BOOTSTRAP=1." >&2
    exit 3
  fi
  VENV_DIR="${MASK_AUDIT_VENV:-${REPO_ROOT}/../.mask_audit_ui_venv}"
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
  fi
  if ! "${VENV_DIR}/bin/python" -c 'import streamlit, av, pandas, PIL, numpy' >/dev/null 2>&1; then
    "${VENV_DIR}/bin/python" -m pip install --disable-pip-version-check -r \
      "${REPO_ROOT}/tools/mask_audit_ui/requirements.txt"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
echo "SAM3 mask audit UI: http://0.0.0.0:${MASK_AUDIT_PORT}" >&2
echo "Store (read-only): ${MASK_AUDIT_STORE}" >&2
echo "Audit database: ${MASK_AUDIT_DB}" >&2
exec "${PYTHON_BIN}" -m streamlit run tools/mask_audit_ui/app.py \
  --server.address 0.0.0.0 \
  --server.port "${MASK_AUDIT_PORT}" \
  --server.headless true \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false
