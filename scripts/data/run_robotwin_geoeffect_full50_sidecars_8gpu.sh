#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${ROBOTWIN_FULL50_SIDECAR_ACTION:-preflight}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
SAM_PYTHON="${SAM_PYTHON:-${REPO_ROOT}/../envs/sam3/bin/python}"

DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
PILOT_MASK_ROOT="${ROBOTWIN_FULL50_PILOT_MASK_ROOT:-${PREP_ROOT}/robotwin_target_masks_geoeffect_full50_pilot_v1}"
MASK_ROOT="${ROBOTWIN_FULL50_MASK_ROOT:-${PREP_ROOT}/robotwin_target_masks_geoeffect_full50_clean_v1}"
GEOMETRY_ROOT="${ROBOTWIN_FULL50_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoeffect_full50_clean_v1}"
PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json"
AUDIT_ROOT="${REPO_ROOT}/artifacts/robotwin_geoeffect/full50_sidecars_v1"
PILOT_AUDIT="${AUDIT_ROOT}/mask_pilot_audit.json"
SIDECAR_AUDIT="${AUDIT_ROOT}/sidecar_audit.json"

fail() {
  echo "[robotwin-full50-sidecars:error] $*" >&2
  exit 2
}

case "${ACTION}" in preflight|pilot|collect|audit) ;; *) fail "action must be preflight, pilot, collect, or audit" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the full-50 sidecar job requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -x "${SAM_PYTHON}" ]] || fail "SAM3 Python is not executable: ${SAM_PYTHON}"
for path in "${PROTOCOL}" "${DATASET_ROOT}/meta/info.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
mkdir -p "${AUDIT_ROOT}/logs"
exec {LOCK_FD}>"${AUDIT_ROOT}/.full50-sidecars.lock"
flock -n "${LOCK_FD}" || fail "another full-50 sidecar process is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

mapfile -t MISSING_ARCHIVES < <("${PYTHON_BIN}" - "${ARCHIVE_ROOT}" <<'PY'
import sys
from pathlib import Path
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
root = Path(sys.argv[1])
for task in OFFICIAL_TASK_NAMES:
    if not (root / task / "aloha-agilex_clean_50.zip").is_file():
        print(task)
PY
)
if (( ${#MISSING_ARCHIVES[@]} > 0 )); then
  printf '[robotwin-full50-sidecars] missing clean archives (%d/50): %s\n' \
    "${#MISSING_ARCHIVES[@]}" "${MISSING_ARCHIVES[*]}" >&2
  fail "download them outside the queued GPU job with: ROBOTWIN_DOWNLOAD_SCOPE=all-clean bash scripts/setup/run_prepare_robotwin2_day10_assets.sh"
fi

if [[ "${ACTION}" == "preflight" ]]; then
  echo "[robotwin-full50-sidecars:preflight] PASS archives=50/50 action_next=pilot"
  exit 0
fi

run_pilot() {
  echo "[robotwin-full50-sidecars] run SAM3 pilot: one clean episode for each of 50 tasks"
  ONE_EPISODE_PER_TASK=true MASK_OUTPUT_DIR="${PILOT_MASK_ROOT}" \
    bash scripts/mask/run_robotwin2_sam3_clean_8gpu.sh \
    >"${AUDIT_ROOT}/logs/mask_pilot.log" 2>&1
  "${PYTHON_BIN}" scripts/analysis/audit_robotwin_full50_mask_pilot.py \
    --mask-root "${PILOT_MASK_ROOT}" --output "${PILOT_AUDIT}" \
    >"${AUDIT_ROOT}/logs/mask_pilot_audit.log"
  echo "[robotwin-full50-sidecars:pilot] PASS report=${PILOT_AUDIT}"
}

if [[ "${ACTION}" == "pilot" ]]; then
  run_pilot
  exit 0
fi

if [[ "${ACTION}" == "collect" ]]; then
  if [[ ! -s "${PILOT_AUDIT}" ]]; then
    run_pilot
  fi
  "${PYTHON_BIN}" - "${PILOT_AUDIT}" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
assert value["format"] == "robotwin_full50_mask_pilot_audit_v1"
assert value["status"] == "PASS"
assert value["task_count"] == 50
assert value["tasks_with_any_two_view_support"] == 50
PY

  echo "[robotwin-full50-sidecars] generate target-only masks for 2,500 clean episodes"
  ONE_EPISODE_PER_TASK=false MASK_OUTPUT_DIR="${MASK_ROOT}" \
    bash scripts/mask/run_robotwin2_sam3_clean_8gpu.sh \
    >"${AUDIT_ROOT}/logs/mask_full50.log" 2>&1

  echo "[robotwin-full50-sidecars] export exact K/T and action anchors; no sensor depth"
  DOWNLOAD_MISSING=false GEOMETRY_OUTPUT_DIR="${GEOMETRY_ROOT}" \
    bash scripts/geometry/run_robotwin2_geometry_clean.sh \
    >"${AUDIT_ROOT}/logs/geometry_full50.log" 2>&1
fi

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_full50_sidecars.py \
  --protocol "${PROTOCOL}" --mask-root "${MASK_ROOT}" \
  --geometry-root "${GEOMETRY_ROOT}" --output "${SIDECAR_AUDIT}" \
  >"${AUDIT_ROOT}/logs/sidecar_audit.log"
echo "[robotwin-full50-sidecars:done] audit=${SIDECAR_AUDIT}"
