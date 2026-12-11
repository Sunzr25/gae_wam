#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${GEOPROOF_PREP_ACTION:-collect}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
PROTOCOL="${GEOPROOF_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoproof_fourway_v1.json}"
MASK_ROOT="${GEOPROOF_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${GEOPROOF_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
AUDIT_ROOT="${GEOPROOF_AUDIT_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoproof/teacher_prep_v1}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
MIN_FREE_GIB="${MIN_FREE_GIB:-80}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"


TASK_INDICES=(0 1 8 17 41)
TASK_NAMES=(adjust_bottle beat_block_hammer handover_block open_microwave scan_object)

fail() {
  echo "[robotwin-geoproof-prep:error] $*" >&2
  exit 2
}

case "${ACTION}" in
  preflight|collect|audit) ;;
  *) fail "GEOPROOF_PREP_ACTION must be preflight, collect, or audit" ;;
esac
[[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || fail "NUM_GPUS must be positive"
(( NUM_GPUS >= ${#TASK_INDICES[@]} )) \
  || fail "Need at least ${#TASK_INDICES[@]} GPUs for the frozen task set"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -f "${PROTOCOL}" ]] || fail "Missing protocol: ${PROTOCOL}"
[[ -d "${DATASET_ROOT}" ]] || fail "Missing unified dataset: ${DATASET_ROOT}"
command -v flock >/dev/null 2>&1 || fail "flock is required"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=()
  for ((index=0; index<NUM_GPUS; index++)); do GPU_IDS+=("${index}"); done
fi
(( ${#GPU_IDS[@]} >= ${#TASK_INDICES[@]} )) \
  || fail "CUDA_VISIBLE_DEVICES exposes fewer than ${#TASK_INDICES[@]} GPUs"

mkdir -p "${AUDIT_ROOT}/logs" "${PREP_ROOT}"
exec {LOCK_FD}>"${AUDIT_ROOT}/.prep.lock"
flock -n "${LOCK_FD}" || fail "another GeoProof preparation owns ${AUDIT_ROOT}/.prep.lock"

AVAILABLE_KIB="$(df -Pk "${PREP_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
(( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

# Match the already validated GeoBind scheduler workaround: use the immutable
# NVIDIA userspace bundle only when its version matches the active driver.
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/setup/prepare_nvidia_vulkan_runtime.py" \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${AUDIT_ROOT}/logs/vulkan_runtime.json"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${AUDIT_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  if [[ ! -e "${FFMPEG_SHIM_DIR}/ffmpeg" ]]; then
    ln -s "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  fi
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

cd "${REPO_ROOT}"

python_task_args=()
for task_index in "${TASK_INDICES[@]}"; do
  python_task_args+=(--task-index "${task_index}")
done

for position in "${!TASK_INDICES[@]}"; do
  archive="${ARCHIVE_ROOT}/${TASK_NAMES[position]}/aloha-agilex_clean_50.zip"
  [[ -f "${archive}" ]] || fail "missing preregistered clean archive: ${archive}"
done

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
    --require collection \
    --robotwin-python "${PYTHON_BIN}" \
    --output-json "${AUDIT_ROOT}/collection_preflight.json" \
    >"${AUDIT_ROOT}/logs/collection_preflight.log"

if [[ "${ACTION}" == "preflight" ]]; then
  echo "[robotwin-geoproof-prep] preflight PASS"
  exit 0
fi

run_audit() {
  "${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoproof_sidecars.py \
    --protocol "${PROTOCOL}" \
    --mask-root "${MASK_ROOT}" \
    --geometry-root "${GEOMETRY_ROOT}" \
    --output "${AUDIT_ROOT}/sidecar_audit.json" \
    2>&1 | tee "${AUDIT_ROOT}/logs/sidecar_audit.log"
}

if [[ "${ACTION}" == "audit" ]]; then
  run_audit
  exit 0
fi

echo "[robotwin-geoproof-prep] preparing exact official replay assets"
for task_index in "${TASK_INDICES[@]}"; do
  task_name="$("${PYTHON_BIN}" -c \
    'import sys; from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES; print(OFFICIAL_TASK_NAMES[int(sys.argv[1])])' \
    "${task_index}")"
  replay_manifest="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/native_replay_manifest.json"
  if [[ ! -f "${replay_manifest}" ]]; then
    "${PYTHON_BIN}" scripts/mask/prepare_robotwin2_native_replay.py \
      --archive-root "${ARCHIVE_ROOT}" \
      --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
      --task-index "${task_index}"
  fi
done

echo "[robotwin-geoproof-prep] collecting five same-trajectory native-mask tasks in parallel"
pids=()
for position in "${!TASK_INDICES[@]}"; do
  task_index="${TASK_INDICES[position]}"
  task_name="${TASK_NAMES[position]}"
  data_dir="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/data"
  if [[ -d "${data_dir}" ]]; then
    episode_count="$(find "${data_dir}" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)"
  else
    episode_count=0
  fi
  if [[ "${episode_count}" -eq 50 ]]; then
    echo "[robotwin-geoproof-prep] reuse ${task_name}: 50 replay episodes"
    pids+=("")
    continue
  fi
  if [[ "${episode_count}" -ne 0 ]]; then
    fail "partial replay output for ${task_name}: ${episode_count}/50; inspect before resuming"
  fi
  log="${AUDIT_ROOT}/logs/collect_${task_name}.log"
  (
    env \
      -u LOCAL_RANK -u RANK -u WORLD_SIZE \
      ROBOTWIN_PYTHON="${PYTHON_BIN}" \
      EXPORT_PYTHON="${PYTHON_BIN}" \
      EXPORT_AFTER_COLLECTION=false \
      NATIVE_MASK_PILOT=false \
      TASK_INDEX="${task_index}" \
      GPU_ID="${GPU_IDS[position]}" \
      bash scripts/mask/run_robotwin2_native_mask_task.sh \
      2>&1 | sed -u "s/^/[${task_name}] /" | tee "${log}"
  ) &
  pids+=("$!")
done

failed=0
for position in "${!pids[@]}"; do
  [[ -z "${pids[position]}" ]] && continue
  if ! wait "${pids[position]}"; then failed=1; fi
done
(( failed == 0 )) || fail "one or more native-mask replay tasks failed; inspect ${AUDIT_ROOT}/logs"

echo "[robotwin-geoproof-prep] exporting RGB-aligned packed target masks"
"${PYTHON_BIN}" scripts/mask/export_robotwin2_native_target_masks.py \
  --dataset-root "${DATASET_ROOT}" \
  --archive-root "${ARCHIVE_ROOT}" \
  --native-root "${ROBOTWIN_VENDOR_ROOT}/data" \
  --native-task-config demo_clean_target_mask \
  --output-dir "${MASK_ROOT}" \
  "${python_task_args[@]}" \
  --observation-offsets 0 16 \
  2>&1 | tee "${AUDIT_ROOT}/logs/export_masks.log"

echo "[robotwin-geoproof-prep] exporting exact K/T without sensor depth"
if [[ ! -f "${GEOMETRY_ROOT}/manifest.json" ]]; then
  "${PYTHON_BIN}" scripts/geometry/export_robotwin2_official_raw.py export \
    --dataset-root "${DATASET_ROOT}" \
    --archive-root "${ARCHIVE_ROOT}" \
    --output-dir "${GEOMETRY_ROOT}" \
    --variants clean \
    "${python_task_args[@]}" \
    --observation-offsets 0 16 \
    2>&1 | tee "${AUDIT_ROOT}/logs/export_geometry.log"
fi

run_audit
echo "[robotwin-geoproof-prep:done] ${AUDIT_ROOT}/sidecar_audit.json"
