#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_PYTHON="${REPO_ROOT}/../.target3d_venv/bin/python"
if [[ ! -x "${DEFAULT_PYTHON}" ]]; then
  DEFAULT_PYTHON="python"
fi

PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
NUM_GPUS="${NUM_GPUS:-8}"
CALIBRATION_ACTION="${CALIBRATION_ACTION:-collect}"
CALIBRATION_ID="${CALIBRATION_ID:-geobind-magcal-v1-tasks5-seeds0-7-20260810-r2}"
PREREGISTRATION="${PREREGISTRATION:-${REPO_ROOT}/configs/eval/geobind_robotwin_magnitude_calibration_v1.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/artifacts/geobind/${CALIBRATION_ID}}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
VULKAN_RUNTIME_MODE="${ROBOTWIN_VULKAN_RUNTIME_MODE:-auto}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

GENERATOR="${REPO_ROOT}/scripts/data/generate_robotwin2_geobind_calibration.py"
MERGER="${REPO_ROOT}/scripts/analysis/merge_geobind_magnitude_calibration.py"
VULKAN_RUNTIME_PREPARER="${REPO_ROOT}/scripts/setup/prepare_nvidia_vulkan_runtime.py"

fail() {
  echo "[geobind-calibration:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || fail "NUM_GPUS must be a positive integer"
[[ "${MIN_FREE_GIB}" =~ ^[1-9][0-9]*$ ]] || fail "MIN_FREE_GIB must be a positive integer"
[[ "${CALIBRATION_ID}" =~ ^[A-Za-z0-9._-]+$ ]] || fail "unsafe CALIBRATION_ID=${CALIBRATION_ID}"
[[ "${CALIBRATION_ID}" != "." && "${CALIBRATION_ID}" != ".." ]] \
  || fail "unsafe CALIBRATION_ID=${CALIBRATION_ID}"
[[ -x "${PYTHON_BIN}" ]] || fail "python is not executable: ${PYTHON_BIN}"
[[ -f "${GENERATOR}" ]] || fail "missing calibration generator: ${GENERATOR}"
[[ -f "${MERGER}" ]] || fail "missing calibration merger: ${MERGER}"
[[ -f "${PREREGISTRATION}" ]] || fail "missing preregistration: ${PREREGISTRATION}"
[[ -f "${VULKAN_RUNTIME_PREPARER}" ]] || fail "missing Vulkan runtime verifier: ${VULKAN_RUNTIME_PREPARER}"
command -v flock >/dev/null 2>&1 || fail "required executable is absent: flock"


if ! ROBOTWIN_DEPENDENCY_REPORT="$(
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import sys

import lxml
from lxml import etree
import yourdfpy

prefix = Path(sys.prefix).resolve()
origins = {
    "lxml": Path(lxml.__file__).resolve(),
    "lxml.etree": Path(etree.__file__).resolve(),
    "yourdfpy": Path(yourdfpy.__file__).resolve(),
}
for name in ("lxml", "lxml.etree"):
    if prefix not in origins[name].parents:
        raise RuntimeError(
            f"{name} resolves outside the project venv: {origins[name]}"
        )
print(" ".join(f"{name}={path}" for name, path in origins.items()))
PY
)"; then
  fail "RoboTwin Python dependency probe failed; install lxml==6.1.1 in ${PYTHON_BIN}'s venv"
fi

case "${CALIBRATION_ACTION}" in
  preflight|collect|merge) ;;
  *) fail "CALIBRATION_ACTION must be preflight, collect, or merge" ;;
esac
case "${VULKAN_RUNTIME_MODE}" in
  auto|bundled|system) ;;
  *) fail "ROBOTWIN_VULKAN_RUNTIME_MODE must be auto, bundled, or system" ;;
esac


command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
NVIDIA_DRIVER_VERSION="$({
  nvidia-smi --query-gpu=driver_version --format=csv,noheader
} | sort -u)"
if [[ "${NVIDIA_DRIVER_VERSION}" == *$'\n'* || ! "${NVIDIA_DRIVER_VERSION}" =~ ^[0-9]+([.][0-9]+)+$ ]]; then
  fail "expected one safe NVIDIA driver version, got ${NVIDIA_DRIVER_VERSION@Q}"
fi
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${NVIDIA_DRIVER_VERSION}"
VULKAN_RUNTIME_REPORT="system"
USE_BUNDLED_VULKAN=0
if [[ "${VULKAN_RUNTIME_MODE}" == "bundled" ]]; then
  USE_BUNDLED_VULKAN=1
elif [[ "${VULKAN_RUNTIME_MODE}" == "auto" && -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  USE_BUNDLED_VULKAN=1
fi
if (( USE_BUNDLED_VULKAN == 1 )); then
  VULKAN_RUNTIME_REPORT="$({
    env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
      "${PYTHON_BIN}" "${VULKAN_RUNTIME_PREPARER}" \
        --output-root "${VULKAN_RUNTIME_ROOT}" \
        --verify-only
  })" || fail "bundled NVIDIA Vulkan runtime verification failed for ${VULKAN_RUNTIME_DIR}"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
elif [[ "${VULKAN_RUNTIME_MODE}" == "bundled" ]]; then
  fail "bundled Vulkan runtime is unavailable: ${VULKAN_RUNTIME_DIR}"
fi

if [[ "${OUTPUT_DIR}" != /* || "${OUTPUT_DIR}" == *$'\n'* || "${OUTPUT_DIR}" == *:* ]]; then
  fail "OUTPUT_DIR must be one safe absolute path: ${OUTPUT_DIR}"
fi
OUTPUT_DIR="$(readlink -m -- "${OUTPUT_DIR}")"
case "${OUTPUT_DIR}" in
  /|"${REPO_ROOT}"|"${REPO_ROOT}/artifacts"|"${REPO_ROOT}/artifacts/geobind")
    fail "refusing broad OUTPUT_DIR=${OUTPUT_DIR}"
    ;;
  "${REPO_ROOT}/artifacts/geobind/"*) ;;
  *) fail "OUTPUT_DIR must stay under ${REPO_ROOT}/artifacts/geobind" ;;
esac

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=()
  for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
    GPU_IDS+=("${gpu_index}")
  done
fi
if (( ${#GPU_IDS[@]} < NUM_GPUS )); then
  fail "NUM_GPUS=${NUM_GPUS}, but CUDA_VISIBLE_DEVICES exposes only ${#GPU_IDS[@]} devices"
fi
for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
  [[ -n "${GPU_IDS[gpu_index]}" ]] || fail "empty GPU identifier at index ${gpu_index}"
done

# RoboTwin's converter invokes the literal command `ffmpeg`.  Reuse the same
# private, non-destructive shim policy as the canonical pair collector.
FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$(command -v ffmpeg || true)"
fi
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" - <<'PY'
import imageio_ffmpeg
print(imageio_ffmpeg.get_ffmpeg_exe())
PY
)"
fi
if [[ "${FFMPEG_BIN}" != /* || "${FFMPEG_BIN}" == *:* || "${FFMPEG_BIN}" == *$'\n'* ]]; then
  fail "invalid ffmpeg path: ${FFMPEG_BIN}"
fi
FFMPEG_BIN="$(readlink -f -- "${FFMPEG_BIN}")"
[[ -f "${FFMPEG_BIN}" && -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is not executable: ${FFMPEG_BIN}"
"${FFMPEG_BIN}" -version >/dev/null 2>&1 || fail "ffmpeg version probe failed"
FFMPEG_DIR="$(dirname -- "${FFMPEG_BIN}")"
if [[ "$(basename -- "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${ROBOTWIN_FFMPEG_SHIM_DIR:-${REPO_ROOT}/artifacts/runtime/robotwin_ffmpeg/bin}"
  [[ "${FFMPEG_SHIM_DIR}" == /* && "${FFMPEG_SHIM_DIR}" != *:* && "${FFMPEG_SHIM_DIR}" != *$'\n'* ]] \
    || fail "invalid ffmpeg shim directory: ${FFMPEG_SHIM_DIR}"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  FFMPEG_SHIM="${FFMPEG_SHIM_DIR}/ffmpeg"
  if [[ ! -e "${FFMPEG_SHIM}" && ! -L "${FFMPEG_SHIM}" ]]; then
    ln -s -- "${FFMPEG_BIN}" "${FFMPEG_SHIM}"
  fi
  [[ -L "${FFMPEG_SHIM}" && "$(readlink -f -- "${FFMPEG_SHIM}")" == "${FFMPEG_BIN}" ]] \
    || fail "conflicting ffmpeg shim: ${FFMPEG_SHIM}"
  FFMPEG_DIR="${FFMPEG_SHIM_DIR}"
fi

export PATH="${FFMPEG_DIR}:${PATH}"
export IMAGEIO_FFMPEG_EXE="${FFMPEG_BIN}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

mkdir -p "${OUTPUT_DIR}" "${OUTPUT_DIR}/logs" "${OUTPUT_DIR}/shards"
COLLECTION_LOCK_FILE="${OUTPUT_DIR}/.collection.lock"
exec {COLLECTION_LOCK_FD}>"${COLLECTION_LOCK_FILE}"
flock -n "${COLLECTION_LOCK_FD}" \
  || fail "another calibration process already owns ${COLLECTION_LOCK_FILE}"
AVAILABLE_KIB="$(df -Pk "${OUTPUT_DIR}" | awk 'NR==2 {print $4}')"
REQUIRED_KIB="$((MIN_FREE_GIB * 1024 * 1024))"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "could not determine free space for ${OUTPUT_DIR}"
if (( AVAILABLE_KIB < REQUIRED_KIB )); then
  fail "shared disk has $((AVAILABLE_KIB / 1024 / 1024)) GiB free; ${MIN_FREE_GIB} GiB required"
fi

cd "${REPO_ROOT}"

merge_shards() {
  "${PYTHON_BIN}" "${MERGER}" \
    --calibration-root "${OUTPUT_DIR}" \
    --calibration-preregistration "${PREREGISTRATION}" \
    --expected-num-shards "${NUM_GPUS}" \
    --output "${OUTPUT_DIR}/calibration_manifest.json"
}

if [[ "${CALIBRATION_ACTION}" == "merge" ]]; then
  merge_shards
  exit 0
fi

run_preflight() {
  local shard_index="$1"
  env \
    -u LOCAL_RANK -u RANK -u WORLD_SIZE \
    CUDA_VISIBLE_DEVICES="${GPU_IDS[shard_index]}" \
    "${PYTHON_BIN}" "${GENERATOR}" \
      --calibration-preregistration "${PREREGISTRATION}" \
      --calibration-shard-index "${shard_index}" \
      --calibration-num-shards "${NUM_GPUS}" \
      --preflight-only
}

run_all_preflights() {
  local run_started_at="$1"
  local preflight_failed=0
  local preflight_pids=()
  for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
    preflight_log="${OUTPUT_DIR}/logs/preflight_shard_$(printf '%02d' "${shard_index}").log"
    echo "[run ${run_started_at}] preflight shard=${shard_index}" >>"${preflight_log}"
    (
      run_preflight "${shard_index}" >>"${preflight_log}" 2>&1
    ) &
    preflight_pids+=("$!")
  done
  for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
    if ! wait "${preflight_pids[shard_index]}"; then
      echo "[geobind-calibration:error] preflight failed for shard ${shard_index}; inspect ${OUTPUT_DIR}/logs" >&2
      preflight_failed=1
    fi
  done
  (( preflight_failed == 0 )) || fail "one or more worker-local preflights failed before manifest creation"
  echo "[geobind-calibration] all ${NUM_GPUS} shard preflights passed"
}

if [[ "${CALIBRATION_ACTION}" == "preflight" ]]; then
  run_all_preflights "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  exit 0
fi

echo "[geobind-calibration] id=${CALIBRATION_ID} gpus=${NUM_GPUS} output=${OUTPUT_DIR}"
echo "[geobind-calibration] preregistration=${PREREGISTRATION} ffmpeg=${FFMPEG_BIN}"
echo "[geobind-calibration] python_deps=${ROBOTWIN_DEPENDENCY_REPORT}"
echo "[geobind-calibration] nvidia_driver=${NVIDIA_DRIVER_VERSION} vulkan_mode=${VULKAN_RUNTIME_MODE} vulkan_runtime=${VULKAN_RUNTIME_REPORT}"
DRI_RENDER_NODE_COUNT=0
if [[ -d /dev/dri ]]; then
  DRI_RENDER_NODE_COUNT="$(find /dev/dri -maxdepth 1 -type c -name 'renderD*' | wc -l)"
fi
echo "[geobind-calibration] nvidia_driver_capabilities=${NVIDIA_DRIVER_CAPABILITIES:-unset} modeset=$([[ -c /dev/nvidia-modeset ]] && echo present || echo absent) dri_render_nodes=${DRI_RENDER_NODE_COUNT}"
echo "[geobind-calibration] free_gib=$((AVAILABLE_KIB / 1024 / 1024)) minimum_gib=${MIN_FREE_GIB}"
RUN_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Preflight every assigned shard before starting any expensive rollout.  This
# validates that the union of worker-local assignments is runnable in the
# submitted image and prevents discovering a missing task asset hours later.
run_all_preflights "${RUN_STARTED_AT}"
echo "[geobind-calibration] all shard preflights passed; starting rollouts"

pids=()
for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
  shard_label="$(printf '%02d' "${shard_index}")"
  shard_root="${OUTPUT_DIR}/shards/shard_${shard_label}"
  shard_log="${OUTPUT_DIR}/logs/shard_${shard_label}.log"
  mkdir -p "${shard_root}"
  echo "[run ${RUN_STARTED_AT}] collect shard=${shard_label}" >>"${shard_log}"
  (
    set +e
    env \
      -u LOCAL_RANK -u RANK -u WORLD_SIZE \
      CUDA_VISIBLE_DEVICES="${GPU_IDS[shard_index]}" \
      "${PYTHON_BIN}" "${GENERATOR}" \
        --calibration-preregistration "${PREREGISTRATION}" \
        --calibration-shard-index "${shard_index}" \
        --calibration-num-shards "${NUM_GPUS}" \
        --output-dir "${shard_root}" \
        2>&1 | sed -u "s/^/[shard ${shard_label}] /" | tee -a "${shard_log}"
    pipeline_status=("${PIPESTATUS[@]}")
    for status in "${pipeline_status[@]}"; do
      if (( status != 0 )); then
        exit "${status}"
      fi
    done
    exit 0
  ) &
  pids+=("$!")
done

failed=0
for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
  if ! wait "${pids[shard_index]}"; then
    echo "[geobind-calibration:error] shard ${shard_index} failed; its receipts and incremental manifest were preserved" >&2
    failed=1
  fi
done
if (( failed != 0 )); then
  fail "one or more shards failed; inspect ${OUTPUT_DIR}/logs before retrying the same CALIBRATION_ID"
fi

merge_shards
echo "[geobind-calibration] complete manifest=${OUTPUT_DIR}/calibration_manifest.json"
