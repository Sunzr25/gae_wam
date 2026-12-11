#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-python}"
EXPORT_PYTHON="${EXPORT_PYTHON:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
TASK_INDEX="${TASK_INDEX:-${1:-0}}"
GPU_ID="${GPU_ID:-${2:-0}}"
NATIVE_MASK_PILOT="${NATIVE_MASK_PILOT:-true}"

LOG_ROOT="${ROBOTWIN_NATIVE_LOG_ROOT:-${REPO_ROOT}/artifacts/logs/robotwin_native_mask}"
RUN_STAMP="$(date -u +%Y%m%d_%H%M%S)"
RUN_ID="task${TASK_INDEX}-${RUN_STAMP}"
RUN_LOG="${LOG_ROOT}/${RUN_ID}.log"
RUN_STATUS="${LOG_ROOT}/${RUN_ID}.status"
mkdir -p "${LOG_ROOT}"


exec 3>&1 4>&2
exec > >(tee -a "${RUN_LOG}") 2>&1
TEE_PID=$!

record_exit_status() {
  local exit_code=$?
  trap - EXIT
  set +e
  local temporary="${RUN_STATUS}.tmp-$$"
  {
    echo "run_id=${RUN_ID}"
    echo "task_index=${TASK_INDEX}"
    echo "start_utc=${RUN_STAMP}"
    echo "end_utc=$(date -u +%Y%m%d_%H%M%S)"
    echo "exit_code=${exit_code}"
    echo "log=${RUN_LOG}"
  } > "${temporary}"
  mv "${temporary}" "${RUN_STATUS}"
  echo "[robotwin-native-mask] exit=${exit_code} log=${RUN_LOG} status=${RUN_STATUS}"


  exec 1>&3 2>&4
  local tee_exit=0
  wait "${TEE_PID}" || tee_exit=$?
  if (( tee_exit != 0 )); then
    echo "[robotwin-native-mask] warning: tee exited ${tee_exit}" >&2
  fi
  exec 3>&- 4>&-
  exit "${exit_code}"
}
trap record_exit_status EXIT

echo "[robotwin-native-mask] run_id=${RUN_ID}"
echo "[robotwin-native-mask] repo=${REPO_ROOT} vendor=${ROBOTWIN_VENDOR_ROOT}"
echo "[robotwin-native-mask] robotwin_python=${ROBOTWIN_PYTHON} export_python=${EXPORT_PYTHON}"

cd "${REPO_ROOT}"
TASK_NAME="$(${EXPORT_PYTHON} -c \
  'import sys; from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES; print(OFFICIAL_TASK_NAMES[int(sys.argv[1])])' \
  "${TASK_INDEX}")"

if [ "${NATIVE_MASK_PILOT}" = "true" ]; then
  TASK_CONFIG="demo_clean_target_mask_pilot"
  NATIVE_MASK_STORE="${NATIVE_MASK_STORE:-${PREP_ROOT}/robotwin_native_target_masks_${TASK_NAME}_pilot_v1}"
  EXPORT_SELECTION_ARGS=(--task-index "${TASK_INDEX}" --one-episode-per-task)
  AUDIT_COMPLETION_ARGS=(--require-complete)
elif [ "${NATIVE_MASK_PILOT}" = "false" ]; then
  TASK_CONFIG="demo_clean_target_mask"
  NATIVE_MASK_STORE="${NATIVE_MASK_STORE:-${PREP_ROOT}/robotwin_native_target_masks_clean_v1}"
  EXPORT_SELECTION_ARGS=(--process-task-index "${TASK_INDEX}")
  AUDIT_COMPLETION_ARGS=()
else
  echo "NATIVE_MASK_PILOT must be true or false." >&2
  exit 2
fi

missing_prerequisite=false
for required in \
  "${ROBOTWIN_VENDOR_ROOT}/assets/objects" \
  "${ROBOTWIN_VENDOR_ROOT}/assets/embodiments" \
  "${ROBOTWIN_VENDOR_ROOT}/task_config/${TASK_CONFIG}.yml" \
  "${DATASET_ROOT}"; do
  if [ ! -e "${required}" ]; then
    echo "Missing RoboTwin prerequisite: ${required}" >&2
    missing_prerequisite=true
  fi
done

if ! command -v "${ROBOTWIN_PYTHON}" >/dev/null 2>&1; then
  echo "Missing RoboTwin Python executable: ${ROBOTWIN_PYTHON}" >&2
  missing_prerequisite=true
elif ! "${ROBOTWIN_PYTHON}" - <<'PY'
import importlib.util
import sys

required = ("h5py", "sapien")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print(
        "[robotwin-native-mask] missing Python modules: " + ", ".join(missing),
        file=sys.stderr,
    )
    raise SystemExit(1)

import sapien
print(f"[robotwin-native-mask] sapien={sapien.__file__}")
PY
then
  echo "ROBOTWIN_PYTHON cannot import sapien and h5py: ${ROBOTWIN_PYTHON}" >&2
  missing_prerequisite=true
fi

if [ "${missing_prerequisite}" = "true" ]; then
  echo "The LIBERO/OSMesa image is not sufficient for RoboTwin collection." >&2
  echo "RoboTwin requires a SAPIEN-capable Python environment and its downloaded objects/embodiments assets." >&2
  echo "DOWNLOAD_MISSING=true downloads only the official clean trajectory archive; it does not install this environment or these assets." >&2
  echo "Official setup: https://robotwin-platform.github.io/doc/usage/robotwin-install.html" >&2
  exit 2
fi
if [ "${PREFLIGHT_ONLY:-false}" = "true" ]; then
  echo "[robotwin-native-mask] preflight passed; collection intentionally skipped."
  exit 0
fi
mkdir -p "${ARCHIVE_ROOT}" "${PREP_ROOT}"

REPLAY_DIR="${ROBOTWIN_VENDOR_ROOT}/data/${TASK_NAME}/${TASK_CONFIG}"
if [ ! -f "${REPLAY_DIR}/native_replay_manifest.json" ]; then
  PREPARE_ARGS=(
    --archive-root "${ARCHIVE_ROOT}"
    --robotwin-root "${ROBOTWIN_VENDOR_ROOT}"
    --task-config "${TASK_CONFIG}"
    --task-index "${TASK_INDEX}"
  )
  if [ "${DOWNLOAD_MISSING:-false}" = "true" ]; then
    PREPARE_ARGS+=(--download-missing)
  fi
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
    "${EXPORT_PYTHON}" scripts/mask/prepare_robotwin2_native_replay.py \
    "${PREPARE_ARGS[@]}"
else
  echo "[robotwin-native-mask] reuse replay assets: ${REPLAY_DIR}"
fi

echo "[robotwin-native-mask] collect task=${TASK_NAME} index=${TASK_INDEX} gpu=${GPU_ID}"
cd "${ROBOTWIN_VENDOR_ROOT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONWARNINGS=ignore::UserWarning \
  "${ROBOTWIN_PYTHON}" script/collect_data.py "${TASK_NAME}" "${TASK_CONFIG}"

if [ "${EXPORT_AFTER_COLLECTION:-true}" != "true" ]; then
  echo "[robotwin-native-mask] collection complete; export skipped."
  exit 0
fi

cd "${REPO_ROOT}"
echo "[robotwin-native-mask] validate RGB alignment and export task=${TASK_NAME}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${EXPORT_PYTHON}" scripts/mask/export_robotwin2_native_target_masks.py \
  --dataset-root "${DATASET_ROOT}" \
  --archive-root "${ARCHIVE_ROOT}" \
  --native-root "${ROBOTWIN_VENDOR_ROOT}/data" \
  --native-task-config "${TASK_CONFIG}" \
  --output-dir "${NATIVE_MASK_STORE}" \
  "${EXPORT_SELECTION_ARGS[@]}" \
  --observation-offsets 0 16

PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${EXPORT_PYTHON}" scripts/mask/audit_robotwin2_mask_store.py \
  --mask-store "${NATIVE_MASK_STORE}" \
  "${AUDIT_COMPLETION_ARGS[@]}" \
  --output-json "${NATIVE_MASK_STORE}/audit.partial.json"

ARCHIVE_PATH="$(${EXPORT_PYTHON} -c \
  'import sys; from pathlib import Path; from scripts.geometry.export_robotwin2_official_raw import _resolve_local_archive; print(_resolve_local_archive(Path(sys.argv[1]), task=sys.argv[2], variant="clean", count=50))' \
  "${ARCHIVE_ROOT}" "${TASK_NAME}")"
GLOBAL_EPISODE="$((TASK_INDEX * 550))"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${EXPORT_PYTHON}" scripts/mask/render_robotwin2_mask_store.py \
  --mask-store "${NATIVE_MASK_STORE}" \
  --archive "${ARCHIVE_PATH}" \
  --global-episode "${GLOBAL_EPISODE}" \
  --output "${NATIVE_MASK_STORE}/audits/${TASK_NAME}_episode0.png"

echo "[robotwin-native-mask] task complete: ${TASK_NAME}"
echo "Replay HDF5 is retained at ${REPLAY_DIR}/data for inspection."
