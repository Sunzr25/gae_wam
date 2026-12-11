#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[b12-smoke:error] exactly eight GPUs are required" >&2
  exit 2
}

BATCH_SIZE="${ROBOTWIN_OPTIMIZER_SMOKE_BATCH_SIZE:-12}"
GRADIENT_ACCUMULATION_STEPS="${ROBOTWIN_OPTIMIZER_SMOKE_GRAD_ACCUM:-4}"
[[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || {
  echo "[optimizer-smoke:error] batch size must be positive" >&2
  exit 2
}
[[ "${GRADIENT_ACCUMULATION_STEPS}" =~ ^[1-9][0-9]*$ ]] || {
  echo "[optimizer-smoke:error] gradient accumulation must be positive" >&2
  exit 2
}
GLOBAL_BATCH=$((BATCH_SIZE * NUM_GPUS * GRADIENT_ACCUMULATION_STEPS))
[[ "${GLOBAL_BATCH}" -eq 384 ]] || {
  echo "[optimizer-smoke:error] effective global batch must remain 384, got ${GLOBAL_BATCH}" >&2
  exit 2
}

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${DATA_ROOT}/robotwin_unified"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_MODEL="${MODEL_ROOT}/qwen/Qwen3-4B"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
TASK_INDICES="0,1,3,6,8,17,19,25,26,28,35,37,41,44,46"

SMOKE_ID="${ROBOTWIN_B12_SMOKE_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
OUTPUT_DIR="/data/user/gae_wam/ImageWAM/runs/smoke/robotwin-geoeffect-b${BATCH_SIZE}-a${GRADIENT_ACCUMULATION_STEPS}-${SMOKE_ID}"
mkdir -p "${OUTPUT_DIR}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${REPO_ROOT}/third_party/lerobot/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1
export IMAGEWAM_MEM_TRIM_EVERY=10
export IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export WANDB_DISABLED=true

echo "[optimizer-smoke] batch_per_gpu=${BATCH_SIZE} accumulation=${GRADIENT_ACCUMULATION_STEPS} global_batch=${GLOBAL_BATCH} steps=20"
echo "[optimizer-smoke] output=${OUTPUT_DIR}"

TASK=robotwin_flux2_klein_4b_geoeffect_from_init_scaleup15_s15000_imagewam \
ZERO_STAGE=1 \
bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
  "output_dir=${OUTPUT_DIR}" \
  "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
  "model.qwen3_model_spec=${QWEN_MODEL}" \
  "model.action_dit_pretrained_path=${ACTION_INIT}" \
  "data.train.dataset_dirs=[${DATASET_ROOT}]" \
  "data.val.dataset_dirs=[${DATASET_ROOT}]" \
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
  "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
  "data.train.qwen_context_len=512" \
  "data.val.qwen_context_len=512" \
  "data.train.pretrained_norm_stats=${DATASET_STATS}" \
  "data.val.pretrained_norm_stats=${DATASET_STATS}" \
  "data.train.lerobot_v3_index_cache=null" \
  "data.val.lerobot_v3_index_cache=null" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDICES}]}" \
  "++data.val.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDICES}]}" \
  "data.train.val_set_proportion=0.01" \
  "data.val.val_set_proportion=0.01" \
  "++data.train.val_split_level=episode" \
  "++data.val.val_split_level=episode" \
  "batch_size=${BATCH_SIZE}" \
  "gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS}" \
  "learning_rate=1.0e-4" \
  "geometric_effect_learning_rate=1.0e-4" \
  "num_epochs=100" \
  "max_steps=20" \
  "stop_after_steps=null" \
  "warmup_steps=1" \
  "save_every=0" \
  "eval_every=0" \
  "save_training_state=false" \
  "log_every=1" \
  "rank_timer_every=5" \
  "wandb.enabled=false" \
  "tensorboard.enabled=false" \
  "resume=null" \
  "target_component_resume=null" \
  2>&1 | tee "${OUTPUT_DIR}/train.log"

if find "${OUTPUT_DIR}/checkpoints" -type f -print -quit 2>/dev/null | grep -q .; then
  echo "[optimizer-smoke:error] diagnostic unexpectedly wrote a checkpoint" >&2
  exit 3
fi
echo "[optimizer-smoke:done] PASS output=${OUTPUT_DIR}"
