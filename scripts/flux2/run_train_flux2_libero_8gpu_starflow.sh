#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${REPO_ROOT}"


export DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data/libero_mujoco3.3.2}"
export MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"
export FLUX2_SRC="${FLUX2_SRC:-${REPO_ROOT}/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export RUN_ID="${RUN_ID:-libero-imagewam-512-$(date +%Y%m%d-%H%M%S)}"
export LOG_FILE="${LOG_FILE:-${REPO_ROOT}/logs/train_8gpu_${RUN_ID}.log}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

mkdir -p "${REPO_ROOT}/logs"

echo "[preflight] run_id=${RUN_ID}"
echo "[preflight] repo_root=${REPO_ROOT}"
echo "[preflight] data_root=${DATA_ROOT}"
echo "[preflight] qwen_cache=${QWEN_CACHE_DIR}"
echo "[preflight] language_contract=data_len512/model_len512/qwen3_flux2"
echo "[preflight] log_file=${LOG_FILE}"

if [ "${DRY_RUN:-false}" != "true" ]; then
  GPU_COUNT="$(nvidia-smi -L | wc -l)"
  if [ "${GPU_COUNT}" -ne 8 ]; then
    echo "Expected 8 visible GPUs, got ${GPU_COUNT}." >&2
    exit 2
  fi
fi

GPU_PER_NODE=8 \
TASK_TYPE=libero \
FLUX2_VARIANT=4b \
PRECOMPUTE_QWEN3_CACHE="${PRECOMPUTE_QWEN3_CACHE:-false}" \
VALIDATE_QWEN3_CACHE=true \
ZERO_STAGE=1 \
bash scripts/flux2/run_train_flux2_klein_imagewam.sh \
  data.train.require_text_cache=false \
  data.train.qwen_context_len=512 \
  data.train.qwen_text_cache_format=qwen3_flux2 \
  model.qwen_context_len=512 \
  model.load_text_encoder=false \
  model.flux2_lora_config.enabled=false \
  wandb.enabled="${WANDB_ENABLED:-false}" \
  tensorboard.enabled="${TENSORBOARD_ENABLED:-false}" \
  "$@" \
  2>&1 | tee -a "${LOG_FILE}"
