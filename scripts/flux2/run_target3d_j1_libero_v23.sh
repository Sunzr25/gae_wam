#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export REPO_ROOT
export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

export FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"

export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
export GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
export PRETRAINED_NORM_STATS="${PRETRAINED_NORM_STATS:-${OUTPUT_ROOT}/target3d/libero/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json}"


export RUN_ID="${RUN_ID:-j1-libero-v23-seed42-r3}"
export SEED="${SEED:-42}"
export MAX_STEPS="${MAX_STEPS:-30000}"
export RESUME="${RESUME:-null}"
export ZERO_STAGE="${ZERO_STAGE:-1}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"


export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"


export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"


export MIN_OUTPUT_FREE_GB="${MIN_OUTPUT_FREE_GB:-500}"
export OUTPUT_WRITE_PROBE_MB="${OUTPUT_WRITE_PROBE_MB:-64}"

case "${RESUME}" in
  *j1-libero-v23-seed42-r2*)
    printf 'ERROR: r3 must not resume the geometrically inconsistent r2 state: %s\n' \
      "${RESUME}" >&2
    exit 2
    ;;
esac

run_training() {
  bash "${SCRIPT_DIR}/run_target3d_j1_libero.sh" \
    "wandb.enabled=${WANDB_ENABLED}" \
    "wandb.mode=${WANDB_MODE}" \
    "tensorboard.enabled=${TENSORBOARD_ENABLED}" \
    "$@"
}

cd "${REPO_ROOT}"


case "${TARGET3D_EXECUTE}" in
  1|true|TRUE|yes|YES|on|ON) ;;
  *)
    run_training "$@"
    exit $?
    ;;
esac

RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
LAUNCHER_LOG="${RUN_DIR}/launcher.log"
STATUS_FILE="${RUN_DIR}/run_status.txt"
START_TIME_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
RUN_HOST="$(hostname)"
mkdir -p "${RUN_DIR}"

write_status() {
  local state="$1"
  local exit_code="${2:-}"
  local end_time="${3:-}"
  {
    printf 'state=%s\n' "${state}"
    printf 'run_id=%s\n' "${RUN_ID}"
    printf 'host=%s\n' "${RUN_HOST}"
    printf 'launcher_pid=%s\n' "$$"
    printf 'start_time_utc=%s\n' "${START_TIME_UTC}"
    printf 'end_time_utc=%s\n' "${end_time}"
    printf 'exit_code=%s\n' "${exit_code}"
    printf 'log_file=%s\n' "${LAUNCHER_LOG}"
  } > "${STATUS_FILE}"
}

finalize_status() {
  local exit_code="$?"
  local state="failed"
  if [ "${exit_code}" -eq 0 ]; then
    state="completed"
  fi
  write_status "${state}" "${exit_code}" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
}
trap finalize_status EXIT


export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export TORCH_NCCL_DESYNC_DEBUG="${TORCH_NCCL_DESYNC_DEBUG:-1}"
export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-2000}"
export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"

write_status "running"
{
  printf '\n[target3d-launch] run_id=%s host=%s pid=%s start=%s\n' \
    "${RUN_ID}" "${RUN_HOST}" "$$" "${START_TIME_UTC}"
  printf '[target3d-launch] stdout/stderr=%s\n' "${LAUNCHER_LOG}"
  printf '[target3d-launch] save_every=%s eval_every=%s tensorboard=%s wandb=%s\n' \
    "${SAVE_EVERY}" "${EVAL_EVERY}" "${TENSORBOARD_ENABLED}" "${WANDB_ENABLED}"
  printf '[target3d-storage] output_dir=%s required_free_gb=%s\n' \
    "${RUN_DIR}" "${MIN_OUTPUT_FREE_GB}"
  df -h "${RUN_DIR}"
  df -i "${RUN_DIR}"
} | tee -a "${LAUNCHER_LOG}"

AVAILABLE_KB="$(df -Pk "${RUN_DIR}" | awk 'END {print $4}')"
REQUIRED_KB="$((MIN_OUTPUT_FREE_GB * 1024 * 1024))"
if ! [[ "${AVAILABLE_KB}" =~ ^[0-9]+$ ]]; then
  printf '[target3d-storage] ERROR: could not parse available space from df.\n' \
    | tee -a "${LAUNCHER_LOG}"
  exit 3
fi
if [ "${AVAILABLE_KB}" -lt "${REQUIRED_KB}" ]; then
  printf '[target3d-storage] ERROR: only %s GiB free; refusing to start below %s GiB.\n' \
    "$((AVAILABLE_KB / 1024 / 1024))" "${MIN_OUTPUT_FREE_GB}" \
    | tee -a "${LAUNCHER_LOG}"
  exit 3
fi

set +e
"${PYTHON_BIN}" - "${RUN_DIR}" "${OUTPUT_WRITE_PROBE_MB}" <<'PY' \
  2>&1 | tee -a "${LAUNCHER_LOG}"
import os
import sys
import tempfile

run_dir = sys.argv[1]
probe_mb = int(sys.argv[2])
fd, path = tempfile.mkstemp(prefix=".target3d_write_probe_", dir=run_dir)
try:
    chunk = b"\0" * (1024 * 1024)
    for _ in range(probe_mb):
        os.write(fd, chunk)
    os.fsync(fd)
finally:
    os.close(fd)
    os.unlink(path)
print(f"[target3d-storage] write/fsync probe passed: {probe_mb} MiB")
PY
PROBE_EXIT_CODE="${PIPESTATUS[0]}"
set -e
if [ "${PROBE_EXIT_CODE}" -ne 0 ]; then
  printf '[target3d-storage] ERROR: output write probe failed with exit code %s.\n' \
    "${PROBE_EXIT_CODE}" | tee -a "${LAUNCHER_LOG}"
  exit "${PROBE_EXIT_CODE}"
fi

set +e
run_training "$@" 2>&1 | tee -a "${LAUNCHER_LOG}"
TRAIN_EXIT_CODE="${PIPESTATUS[0]}"
set -e
exit "${TRAIN_EXIT_CODE}"
