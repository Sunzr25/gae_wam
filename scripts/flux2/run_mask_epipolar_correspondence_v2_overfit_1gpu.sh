#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${REPO_ROOT}"

PYTHON_BIN="/data/user/mask3dimagewam/.target3d_venv/bin/python"
DATA_ROOT="/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
FLUX2_SRC="/data/user/gae_wam/ImageWAM/third_party/flux2"
OUTPUT_DIR="${REPO_ROOT}/artifacts/smoke/mask_epipolar_correspondence_v2_overfit"
LOG_PATH="${REPO_ROOT}/artifacts/smoke/mask_epipolar_correspondence_v2_overfit.log"
AUDIT_PATH="${REPO_ROOT}/artifacts/smoke/mask_epipolar_correspondence_v2_overfit_audit.json"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"

export PYTHON_BIN FLUX2_SRC
export IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH=true
export IMAGEWAM_DEBUG_FIXED_RNG_SEED=20260810


export IMAGEWAM_DEBUG_FIXED_DATASET_INDEX=4319
export IMAGEWAM_DEBUG_FIXED_RNG_KEEP_TARGET_STEP=true
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$(dirname "${LOG_PATH}")"
cd "${REPO_ROOT}"
set -o pipefail
TASK=libero_flux2_klein_4b_mask_epipolar_correspondence_smoke_imagewam \
RUN_ID=mask-epipolar-correspondence-v2-overfit \
ZERO_STAGE=1 \
bash scripts/flux2/train_flux2_klein_imagewam.sh 1 \
  "model.flux2_model_path=${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  "model.ae_model_path=${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors" \
  "model.action_dit_pretrained_path=${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt" \
  "+model.target_module.target_action_freeze_base=true" \
  "model.cross_view_fusion.residual_strength=0.0" \
  "data.train.dataset_dirs=${DATASET_DIRS}" \
  "data.train.qwen_text_cache_dir=${DATA_ROOT}/flux2_qwen3_cache_4b_len512" \
  "data.train.pretrained_norm_stats=${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/dataset_stats.json" \
  "data.train.processor.mask_sidecar_dir=${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged" \
  "data.train.processor.geometry_sidecar_dir=${DATA_ROOT}/libero_target_geometry_v1_pseudo" \
  "data.train.processor.geometry_required=true" \
  "resume=${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt" \
  "output_dir=${OUTPUT_DIR}" \
  max_steps=100 batch_size=1 num_workers=0 prefetch_factor=null \
  persistent_workers=false save_every=1000 eval_every=0 log_every=10 \
  warmup_steps=0 cross_view_fusion_learning_rate=1.0e-3 \
  wandb.enabled=false tensorboard.enabled=false \
  2>&1 | tee "${LOG_PATH}"

"${PYTHON_BIN}" scripts/analysis/audit_mask_epipolar_correspondence_overfit.py \
  --log "${LOG_PATH}" \
  --output "${AUDIT_PATH}"

echo "[v2-overfit:done] log=${LOG_PATH} audit=${AUDIT_PATH}"
