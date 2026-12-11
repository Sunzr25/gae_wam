#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
ARTIFACT_ROOT="${GEOEFFECT_FALLBACK_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2}"
ARCHIVE_RECEIPT="${ARTIFACT_ROOT}/fallback_archive_receipt.json"
PILOT_MASK_ROOT="${GEOEFFECT_FALLBACK_PILOT_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2_pilot/place_can_basket}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"

fail() {
  echo "[geoeffect-fallback-pilot:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "fallback pilot must run inside the retained eight-GPU allocation"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in "${ARCHIVE_RECEIPT}" "${DATASET_ROOT}/meta/info.json"; do
  [[ -s "${path}" ]] || fail "missing pilot input: ${path}"
done
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
command -v flock >/dev/null 2>&1 || fail "flock is required"
mkdir -p "${ARTIFACT_ROOT}/pilot_logs" "${ARTIFACT_ROOT}/runtime"
exec {LOCK_FD}>"${ARTIFACT_ROOT}/.fallback_pilot.lock"
flock -n "${LOCK_FD}" || fail "another fallback pilot is active"

AVAILABLE_KIB="$(df -Pk "${PREP_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine free shared-disk space"
(( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${ARTIFACT_ROOT}/pilot_logs/vulkan_runtime.json"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${ARTIFACT_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  [[ -e "${FFMPEG_SHIM_DIR}/ffmpeg" ]] \
    || ln -s "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
    --require collection --robotwin-python "${PYTHON_BIN}" \
    --output-json "${ARTIFACT_ROOT}/fallback_pilot_preflight.json" \
    >"${ARTIFACT_ROOT}/pilot_logs/collection_preflight.log"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} == 8 )) || fail "expected exactly eight visible GPUs"

NATIVE_SOURCE="${REPO_ROOT}/scripts/mask/run_robotwin2_native_mask_task.sh"
NATIVE_RUNNER="${ARTIFACT_ROOT}/runtime/run_robotwin2_native_mask_task.sh"
cp "${NATIVE_SOURCE}" "${NATIVE_RUNNER}.tmp-$$"
chmod 0555 "${NATIVE_RUNNER}.tmp-$$"
mv -f "${NATIVE_RUNNER}.tmp-$$" "${NATIVE_RUNNER}"

env -u LOCAL_RANK -u RANK -u WORLD_SIZE \
  REPO_ROOT="${REPO_ROOT}" ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT}" \
  ROBOTWIN_DATA_ROOT="${DATA_ROOT}" ROBOTWIN_ROOT="${DATASET_ROOT}" \
  ROBOTWIN_PREP_ROOT="${PREP_ROOT}" ROBOTWIN_ARCHIVE_ROOT="${ARCHIVE_ROOT}" \
  ROBOTWIN_PYTHON="${PYTHON_BIN}" EXPORT_PYTHON="${PYTHON_BIN}" \
  NATIVE_MASK_PILOT=true NATIVE_MASK_STORE="${PILOT_MASK_ROOT}" \
  ROBOTWIN_NATIVE_LOG_ROOT="${ARTIFACT_ROOT}/native_pilot_logs" \
  TASK_INDEX=25 GPU_ID="${GPU_IDS[0]}" \
  bash "${NATIVE_RUNNER}" \
  >"${ARTIFACT_ROOT}/pilot_logs/collect_place_can_basket.log" 2>&1

"${PYTHON_BIN}" scripts/data/audit_robotwin_geoeffect_fallback_pilot.py \
  --archive-receipt "${ARCHIVE_RECEIPT}" \
  --dataset-root "${DATASET_ROOT}" --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
  --pilot-mask-root "${PILOT_MASK_ROOT}" \
  --output "${ARTIFACT_ROOT}/fallback_pilot_report.json" \
  >"${ARTIFACT_ROOT}/pilot_logs/fallback_pilot_audit.log" 2>&1

echo "[geoeffect-fallback-pilot] PASS ${ARTIFACT_ROOT}/fallback_pilot_report.json"
