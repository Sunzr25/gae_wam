#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${REPO_ROOT}"


export MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"
export FLUX2_SRC="${FLUX2_SRC:-${REPO_ROOT}/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/data/robotwin2.0/robotwin_unified}"
export ROBOTWIN_PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${REPO_ROOT}/data/robotwin2.0/imagewam_prepared}"
ROBOTWIN_ROOT="$(readlink -f "${ROBOTWIN_ROOT}")"
ROBOTWIN_PREP_ROOT="$(readlink -f "${ROBOTWIN_PREP_ROOT}")"
export ROBOTWIN_ROOT ROBOTWIN_PREP_ROOT
export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${ROBOTWIN_PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export USE_CLEAN_ROBOTWIN="${USE_CLEAN_ROBOTWIN:-true}"
export RUN_ID="${RUN_ID:-robotwin-clean50-imagewam-$(date +%Y%m%d-%H%M%S)}"
export LOG_FILE="${LOG_FILE:-${REPO_ROOT}/logs/train_8gpu_${RUN_ID}.log}"
export PYTHONPATH="${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

export QWEN_MASTER_ADDR="${QWEN_MASTER_ADDR:-127.0.0.1}"
export QWEN_MASTER_PORT="${QWEN_MASTER_PORT:-29610}"
export ROBOTWIN_BATCH_SIZE="${ROBOTWIN_BATCH_SIZE:-6}"
export ROBOTWIN_GRAD_ACCUM="${ROBOTWIN_GRAD_ACCUM:-8}"

if [ "${USE_CLEAN_ROBOTWIN}" = "true" ]; then
  ROBOTWIN_PROTOCOL=clean
else
  ROBOTWIN_PROTOCOL=full
fi
export ROBOTWIN_PROMPT_MANIFEST="${ROBOTWIN_PREP_ROOT}/qwen_prompts_${ROBOTWIN_PROTOCOL}_len512.json"

mkdir -p "${REPO_ROOT}/logs" "${ROBOTWIN_PREP_ROOT}"


exec > >(tee -a "${LOG_FILE}") 2>&1

if [ ! -d "${LEROBOT_SRC}/src/lerobot" ]; then
  echo "Pinned LeRobot source is missing: ${LEROBOT_SRC}" >&2
  echo "Run: bash scripts/setup/prepare_robotwin2_repro.sh" >&2
  exit 2
fi

imagewam_python scripts/data/prepare_robotwin2_imagewam.py \
  --dataset-root "${ROBOTWIN_ROOT}" \
  --output-dir "${ROBOTWIN_PREP_ROOT}" \
  --protocol "${ROBOTWIN_PROTOCOL}" \
  --qwen-context-len 512

if [ -z "${PRECOMPUTE_QWEN3_CACHE:-}" ]; then
  if imagewam_python scripts/flux2/validate_qwen3_cache.py \
    --cache-dir "${QWEN_CACHE_DIR}" \
    --prompt-manifest "${ROBOTWIN_PROMPT_MANIFEST}" \
    --context-len 512 \
    --hidden-dim 7680 \
    --validate-payloads 0 >/dev/null 2>&1; then
    PRECOMPUTE_QWEN3_CACHE=false
  else
    PRECOMPUTE_QWEN3_CACHE=true
  fi
fi
export PRECOMPUTE_QWEN3_CACHE

echo "[preflight] run_id=${RUN_ID}"
echo "[preflight] repo_root=${REPO_ROOT}"
echo "[preflight] robotwin_root=${ROBOTWIN_ROOT}"
echo "[preflight] protocol=${ROBOTWIN_PROTOCOL}"
echo "[preflight] qwen_cache=${QWEN_CACHE_DIR}"
echo "[preflight] precompute_qwen3_cache=${PRECOMPUTE_QWEN3_CACHE}"
echo "[preflight] qwen_rendezvous=${QWEN_MASTER_ADDR}:${QWEN_MASTER_PORT}"
echo "[preflight] language_contract=data_len512/model_len512/qwen3_flux2/compact"
echo "[preflight] batch_contract=micro${ROBOTWIN_BATCH_SIZE}/gpu_accum${ROBOTWIN_GRAD_ACCUM}/global$((ROBOTWIN_BATCH_SIZE * 8 * ROBOTWIN_GRAD_ACCUM))"
echo "[preflight] log_file=${LOG_FILE}"

if [ "${DRY_RUN:-false}" != "true" ]; then
  GPU_COUNT="$(nvidia-smi -L | wc -l)"
  if [ "${GPU_COUNT}" -ne 8 ]; then
    echo "Expected 8 visible GPUs, got ${GPU_COUNT}." >&2
    exit 2
  fi
fi

GPU_PER_NODE=8 \
TASK_TYPE=robotwin \
FLUX2_VARIANT=4b \
USE_CLEAN_ROBOTWIN="${USE_CLEAN_ROBOTWIN}" \
AUTO_PREPARE_ROBOTWIN=false \
PRECOMPUTE_QWEN3_CACHE="${PRECOMPUTE_QWEN3_CACHE}" \
QWEN_CACHE_COMPACT=true \
VALIDATE_QWEN3_CACHE=true \
ZERO_STAGE=1 \
bash scripts/flux2/run_train_flux2_klein_imagewam.sh \
  data.train.require_text_cache=false \
  data.val.require_text_cache=false \
  data.train.qwen_context_len=512 \
  data.val.qwen_context_len=512 \
  data.train.qwen_text_cache_format=qwen3_flux2 \
  data.val.qwen_text_cache_format=qwen3_flux2 \
  model.qwen_context_len=512 \
  model.load_text_encoder=false \
  model.flux2_lora_config.enabled=false \
  batch_size="${ROBOTWIN_BATCH_SIZE}" \
  gradient_accumulation_steps="${ROBOTWIN_GRAD_ACCUM}" \
  wandb.enabled="${WANDB_ENABLED:-false}" \
  tensorboard.enabled="${TENSORBOARD_ENABLED:-false}" \
  "$@"
