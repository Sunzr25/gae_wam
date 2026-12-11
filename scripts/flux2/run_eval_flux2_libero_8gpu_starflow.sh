#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/data/user/gae_wam/ImageWAM"
ENV_ACTIVATE="${REPO_ROOT}/scripts/activate_imagewam_worker.sh"
CKPT_DEFAULT="${REPO_ROOT}/runs/libero_flux2_klein_4b_base_imagewam/libero-full-20260713-101223/checkpoints/weights/step_034720.pt"
STATS_DEFAULT="${REPO_ROOT}/runs/libero_flux2_klein_4b_base_imagewam/libero-full-20260713-101223/dataset_stats.json"

cd "${REPO_ROOT}"
source "${ENV_ACTIVATE}"

set -a
source "${REPO_ROOT}/.env.local"
set +a

export CKPT_PATH="${CKPT_PATH:-${CKPT_DEFAULT}}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${STATS_DEFAULT}}"
export FLUX2_VARIANT=4b
export NUM_GPUS="${NUM_GPUS:-8}"
export NUM_TRIALS="${NUM_TRIALS:-25}"
export MAX_TASKS_PER_GPU=1
export CHUNK_SIZE=5
export TASK_SUITE_NAMES='[libero_10,libero_goal,libero_spatial,libero_object]'
export QWEN_CONTEXT_LEN=512
export ACTION_HORIZON=16
export REPLAN_STEPS=12
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((NUM_GPUS - 1))")"
fi

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[preflight] missing file: ${path}" >&2
    exit 2
  fi
}

require_dir() {
  local path="$1"
  if [[ ! -d "${path}" ]] || ! find "${path}" -mindepth 1 -print -quit | grep -q .; then
    echo "[preflight] missing or empty directory: ${path}" >&2
    exit 2
  fi
}

require_file "${CKPT_PATH}"
require_file "${DATASET_STATS_PATH}"
require_file "${FLUX2_MODEL_PATH}"
require_file "${FLUX2_AE_MODEL_PATH}"
require_file "${FLUX2_QWEN3_MODEL_SPEC}/config.json"
require_dir "${REPO_ROOT}/third_party/LIBERO/libero/libero/assets"
command -v tmux >/dev/null

EXPECTED_GPU_COUNT="${NUM_GPUS}" "${PYTHON_BIN}" - <<'PY'
import os
import torch

expected = int(os.environ["EXPECTED_GPU_COUNT"])
actual = torch.cuda.device_count()
print(f"[preflight] visible_gpu_count={actual}")
if actual != expected:
    raise SystemExit(f"Expected {expected} visible GPUs, found {actual}")
PY

ASSET_COUNT="$(find "${REPO_ROOT}/third_party/LIBERO/libero/libero/assets" -type f | wc -l)"
RUN_STAMP="${EVAL_RUN_STAMP:-$(date -u +%Y%m%d_%H%M%S)}"
OUTPUT_BASE="${EVAL_OUTPUT_BASE:-${REPO_ROOT}/evaluate_results/libero_full8}"
LOG_DIR="${REPO_ROOT}/logs"
LOG_FILE="${LOG_DIR}/libero_eval_8gpu_${RUN_STAMP}.log"
mkdir -p "${OUTPUT_BASE}" "${LOG_DIR}"

echo "[preflight] checkpoint=${CKPT_PATH}"
echo "[preflight] dataset_stats=${DATASET_STATS_PATH}"
echo "[preflight] qwen=${FLUX2_QWEN3_MODEL_SPEC}"
echo "[preflight] libero_asset_files=${ASSET_COUNT}"
echo "[eval] suites=${TASK_SUITE_NAMES}"
echo "[eval] trials_per_task=${NUM_TRIALS}"
echo "[eval] num_gpus=${NUM_GPUS} chunk_size=${CHUNK_SIZE} max_workers_per_gpu=${MAX_TASKS_PER_GPU}"
echo "[eval] launcher_log=${LOG_FILE}"

EXTRA_OVERRIDES=()
if [[ "${EVAL_CREATE_ONLY:-false}" == "true" ]]; then
  EXTRA_OVERRIDES+=(MULTIRUN.create_only=true)
fi

bash "${REPO_ROOT}/scripts/flux2/run_eval_flux2_libero.sh" \
  EVALUATION.output_dir="${OUTPUT_BASE}/${RUN_STAMP}" \
  "${EXTRA_OVERRIDES[@]}" \
  2>&1 | tee "${LOG_FILE}"

if [[ "${EVAL_CREATE_ONLY:-false}" != "true" ]]; then
  SUMMARY_FILE="$(find "${OUTPUT_BASE}" -path "*/${RUN_STAMP}/summary.json" -print -quit)"
  if [[ -z "${SUMMARY_FILE}" ]]; then
    echo "[eval] evaluation exited without a summary.json" >&2
    exit 3
  fi
  echo "[eval] completed summary=${SUMMARY_FILE}"
fi
