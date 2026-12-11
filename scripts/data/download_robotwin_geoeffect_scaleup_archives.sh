#!/usr/bin/env bash
set -euo pipefail


REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
LOG_ROOT="${GEOEFFECT_ARCHIVE_LOG_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_archive_hydration_v1}"
ROBOTWIN_HF_HOME="${ROBOTWIN_HF_HOME:-${DATA_ROOT}/.cache/huggingface}"
MAX_PARALLEL_DOWNLOADS="${MAX_PARALLEL_DOWNLOADS:-3}"

TASK_INDICES=(3 6 11 19 26 28 35 37 44 46)
TASK_NAMES=(
  blocks_ranking_size
  dump_bin_bigbin
  lift_pot
  pick_dual_bottles
  place_cans_plasticbox
  place_dual_shoes
  place_phone_stand
  press_stapler
  stack_blocks_three
  stack_bowls_three
)

fail() {
  echo "[robotwin-geoeffect-archive:error] $*" >&2
  exit 2
}

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ "${MAX_PARALLEL_DOWNLOADS}" =~ ^[1-9][0-9]*$ ]] \
  || fail "MAX_PARALLEL_DOWNLOADS must be positive"
command -v flock >/dev/null 2>&1 || fail "flock is required"

mkdir -p "${ARCHIVE_ROOT}" "${LOG_ROOT}/logs" "${ROBOTWIN_HF_HOME}"
exec {LOCK_FD}>"${LOG_ROOT}/.archive_hydration.lock"
flock -n "${LOCK_FD}" || fail "another archive hydration run is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HOME="${ROBOTWIN_HF_HOME}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
cd "${REPO_ROOT}"

"${PYTHON_BIN}" - <<'PY'
from urllib.request import urlopen

with urlopen("https://huggingface.co", timeout=15) as response:
    if response.status != 200:
        raise SystemExit(f"Hugging Face connectivity check returned {response.status}")
PY

declare -a ACTIVE_PIDS=()
declare -a ACTIVE_NAMES=()
failed=0

reap_downloads() {
  local position pid task_name
  for position in "${!ACTIVE_PIDS[@]}"; do
    pid="${ACTIVE_PIDS[position]}"
    task_name="${ACTIVE_NAMES[position]}"
    if wait "${pid}"; then
      echo "[robotwin-geoeffect-archive] ready ${task_name}"
    else
      echo "[robotwin-geoeffect-archive:error] failed ${task_name}; inspect ${LOG_ROOT}/logs/${task_name}.log" >&2
      failed=1
    fi
  done
  ACTIVE_PIDS=()
  ACTIVE_NAMES=()
}

for position in "${!TASK_INDICES[@]}"; do
  task_index="${TASK_INDICES[position]}"
  task_name="${TASK_NAMES[position]}"
  archive="${ARCHIVE_ROOT}/${task_name}/aloha-agilex_clean_50.zip"
  if [[ -s "${archive}" ]]; then
    echo "[robotwin-geoeffect-archive] reuse ${task_name} ($(stat -c %s "${archive}") bytes)"
    continue
  fi
  echo "[robotwin-geoeffect-archive] download ${task_name}"
  (
    "${PYTHON_BIN}" scripts/mask/prepare_robotwin2_native_replay.py \
      --archive-root "${ARCHIVE_ROOT}" \
      --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
      --task-config demo_clean_target_mask_pilot \
      --task-index "${task_index}" \
      --download-missing
  ) >"${LOG_ROOT}/logs/${task_name}.log" 2>&1 &
  ACTIVE_PIDS+=("$!")
  ACTIVE_NAMES+=("${task_name}")
  if (( ${#ACTIVE_PIDS[@]} >= MAX_PARALLEL_DOWNLOADS )); then
    reap_downloads
  fi
done
if (( ${#ACTIVE_PIDS[@]} > 0 )); then
  reap_downloads
fi

(( failed == 0 )) || fail "one or more archives failed to hydrate"

"${PYTHON_BIN}" - "${ARCHIVE_ROOT}" "${TASK_INDICES[@]}" <<'PY' \
  >"${LOG_ROOT}/archive_inventory.json"
import json
import sys
from pathlib import Path

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES,
    _resolve_local_archive,
)

root = Path(sys.argv[1])
records = []
for raw_index in sys.argv[2:]:
    index = int(raw_index)
    name = OFFICIAL_TASK_NAMES[index]
    archive = _resolve_local_archive(root, task=name, variant="clean", count=50)
    if not archive.is_file() or archive.stat().st_size <= 0:
        raise SystemExit(f"archive missing after hydration: {archive}")
    records.append(
        {"task_index": index, "task_name": name, "path": str(archive), "bytes": archive.stat().st_size}
    )
print(json.dumps({"status": "PASS", "archives": records}, indent=2))
PY

echo "[robotwin-geoeffect-archive] PASS inventory=${LOG_ROOT}/archive_inventory.json"
