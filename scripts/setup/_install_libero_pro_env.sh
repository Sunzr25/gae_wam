#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

LIBERO_PRO_DIR="${LIBERO_PRO_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO}"
LIBERO_PRO_DATA_DIR="${LIBERO_PRO_DATA_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO-data}"
LIBERO_PRO_CONFIG_DIR="${LIBERO_PRO_CONFIG_DIR:-/data/user/mask3dimagewam/.liberopro_imagewam}"
LIBERO_PRO_REPO="${LIBERO_PRO_REPO:-https://github.com/RLinf/LIBERO-PRO.git}"
LIBERO_PRO_COMMIT="${LIBERO_PRO_COMMIT:-0bcf73621c789ffd6ed8858467a89df9ca94fd6b}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

fail() {
  echo "[libero-pro-install:error] $*" >&2
  exit 2
}

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"

if [[ ! -d "${LIBERO_PRO_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${LIBERO_PRO_DIR}")"
  imagewam_run git clone --depth 1 "${LIBERO_PRO_REPO}" "${LIBERO_PRO_DIR}"
fi

current_commit="$(git -C "${LIBERO_PRO_DIR}" rev-parse HEAD)"
if [[ "${current_commit}" != "${LIBERO_PRO_COMMIT}" ]]; then
  imagewam_run git -C "${LIBERO_PRO_DIR}" fetch --depth 1 origin "${LIBERO_PRO_COMMIT}"
  imagewam_run git -C "${LIBERO_PRO_DIR}" checkout --detach "${LIBERO_PRO_COMMIT}"
fi

imagewam_run "${PYTHON_BIN}" -m pip install --no-deps -e "${LIBERO_PRO_DIR}"

probe_bddl="${LIBERO_PRO_DATA_DIR}/bddl_files/libero_goal_lan/open_the_middle_drawer_of_the_cabinet.bddl"
probe_init="${LIBERO_PRO_DATA_DIR}/init_files/libero_goal_lan/open_the_middle_drawer_of_the_cabinet.pruned_init"
if [[ ! -s "${probe_bddl}" || ! -s "${probe_init}" ]]; then
  mkdir -p "${LIBERO_PRO_DATA_DIR}"
  if command -v hf >/dev/null 2>&1; then
    imagewam_run hf download zhouxueyang/LIBERO-Pro \
      --repo-type dataset \
      --include 'bddl_files/libero_*/*' \
      --include 'init_files/libero_*/*' \
      --local-dir "${LIBERO_PRO_DATA_DIR}"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    imagewam_run huggingface-cli download zhouxueyang/LIBERO-Pro \
      --repo-type dataset \
      --include 'bddl_files/libero_*/*' \
      --include 'init_files/libero_*/*' \
      --local-dir "${LIBERO_PRO_DATA_DIR}"
  else
    LIBERO_PRO_DATA_DIR="${LIBERO_PRO_DATA_DIR}" "${PYTHON_BIN}" - <<'PY'
import os

from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="zhouxueyang/LIBERO-Pro",
    repo_type="dataset",
    allow_patterns=["bddl_files/libero_*/*", "init_files/libero_*/*"],
    local_dir=os.environ["LIBERO_PRO_DATA_DIR"],
)
PY
  fi
fi

[[ -s "${probe_bddl}" ]] || fail "LIBERO-Pro BDDL download is incomplete"
[[ -s "${probe_init}" ]] || fail "LIBERO-Pro init-state download is incomplete"

export LIBERO_CONFIG_PATH="${LIBERO_PRO_CONFIG_DIR}"
export LIBERO_PRO_PACKAGE_ROOT="${LIBERO_PRO_DIR}/liberopro/liberopro"
export LIBERO_PRO_DATA_DIR
mkdir -p "${LIBERO_PRO_CONFIG_DIR}"
"${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

import yaml

config_dir = Path(os.environ["LIBERO_CONFIG_PATH"])
package_root = Path(os.environ["LIBERO_PRO_PACKAGE_ROOT"])
data_root = Path(os.environ["LIBERO_PRO_DATA_DIR"])
config = {
    "benchmark_root": str(package_root),
    "bddl_files": str(data_root / "bddl_files"),
    "init_states": str(data_root / "init_files"),
    "datasets": str(data_root / "datasets"),
    "assets": str(package_root / "assets"),
}
with (config_dir / "config.yaml").open("w", encoding="utf-8") as handle:
    yaml.safe_dump(config, handle, sort_keys=True)
PY

LIBERO_BENCHMARK_PROVIDER=liberopro \
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LIBERO_PRO_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" - <<'PY'
from experiments.libero.benchmark_backend import get_benchmark_dict

benchmarks = get_benchmark_dict()
expected = [
    f"{suite}_{suffix}"
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial")
    for suffix in ("lan", "object", "swap", "task")
]
missing = [name for name in expected if name not in benchmarks]
if missing:
    raise RuntimeError(f"LIBERO-Pro suites are missing after install: {missing}")
counts = {name: benchmarks[name]().n_tasks for name in expected}
if any(count != 10 for count in counts.values()):
    raise RuntimeError(f"Expected ten tasks per LIBERO-Pro suite, got: {counts}")
print("[libero-pro-install] benchmark preflight: PASS")
PY

echo "[libero-pro-install] code=${LIBERO_PRO_DIR}@${LIBERO_PRO_COMMIT}"
echo "[libero-pro-install] data=${LIBERO_PRO_DATA_DIR}"
echo "[libero-pro-install] config=${LIBERO_PRO_CONFIG_DIR}/config.yaml"
