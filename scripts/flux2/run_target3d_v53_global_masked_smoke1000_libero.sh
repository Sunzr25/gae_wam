#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CANONICAL_OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
CANONICAL_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
CANONICAL_MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"

require_canonical_env() {
  local name="$1"
  local expected="$2"
  local inherited="${!name:-}"
  if [[ -n "${inherited}" && "${inherited}" != "${expected}" ]]; then
    echo "[v53-smoke:error] inherited ${name} violates the V5.2 comparison contract: ${inherited}" >&2
    exit 2
  fi
  printf -v "${name}" '%s' "${expected}"
  export "${name}"
}

require_canonical_env SEED "42"
require_canonical_env ZERO_STAGE "1"
require_canonical_env OUTPUT_ROOT "${CANONICAL_OUTPUT_ROOT}"
require_canonical_env DATA_ROOT "${CANONICAL_DATA_ROOT}"
require_canonical_env MODEL_ROOT "${CANONICAL_MODEL_ROOT}"
require_canonical_env PYTHON_BIN "/data/user/mask3dimagewam/.target3d_venv/bin/python"
require_canonical_env FLUX2_SRC "/data/user/gae_wam/ImageWAM/third_party/flux2"
require_canonical_env FLUX2_MODEL_PATH "${CANONICAL_MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
require_canonical_env FLUX2_AE_MODEL_PATH "${CANONICAL_MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors"
require_canonical_env FLUX2_QWEN3_MODEL_SPEC "${CANONICAL_MODEL_ROOT}/qwen/Qwen3-4B"
require_canonical_env ACTION_INIT "${CANONICAL_MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt"
require_canonical_env QWEN_CACHE_DIR "${CANONICAL_DATA_ROOT}/flux2_qwen3_cache_4b_len512"
require_canonical_env MASK_SIDECAR_DIR "${CANONICAL_DATA_ROOT}/libero_sam3_masks_v2_3_final/merged"
require_canonical_env GEOMETRY_SIDECAR_DIR "${CANONICAL_DATA_ROOT}/libero_target_geometry_v1_pseudo"
require_canonical_env PRETRAINED_NORM_STATS "${CANONICAL_OUTPUT_ROOT}/target3d/libero/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json"
require_canonical_env LIBERO_SPATIAL_DIR "${CANONICAL_DATA_ROOT}/libero_spatial_no_noops_lerobot"
require_canonical_env LIBERO_OBJECT_DIR "${CANONICAL_DATA_ROOT}/libero_object_no_noops_lerobot"
require_canonical_env LIBERO_GOAL_DIR "${CANONICAL_DATA_ROOT}/libero_goal_no_noops_lerobot"
require_canonical_env LIBERO_10_DIR "${CANONICAL_DATA_ROOT}/libero_10_no_noops_lerobot"

export RUN_ID="${RUN_ID:-target3d-v53-global-masked-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v53-global-masked-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v53-smoke:error] RUN_ID violates the controlled V5.3 naming contract: ${RUN_ID}" >&2
  exit 2
fi
RUN_DIR="${CANONICAL_OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CANONICAL_BASE_CKPT="${CANONICAL_OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
CANONICAL_TARGET_CKPT="${CANONICAL_OUTPUT_ROOT}/target3d/libero/target3d-v5-joint-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"

if [[ "$#" -ne 0 ]]; then
  echo "[v53-smoke:error] this controlled proof accepts no positional Hydra overrides." >&2
  echo "[v53-smoke:error] unexpected argument: $1" >&2
  exit 2
fi
if [[ -n "${RESUME:-}" && "${RESUME}" != "${CANONICAL_BASE_CKPT}" ]]; then
  echo "[v53-smoke:error] inherited RESUME violates fresh-start proof: ${RESUME}" >&2
  exit 2
fi
if [[ -n "${BASE_CKPT:-}" && "${BASE_CKPT}" != "${CANONICAL_BASE_CKPT}" ]]; then
  echo "[v53-smoke:error] inherited BASE_CKPT violates the matched-base contract: ${BASE_CKPT}" >&2
  exit 2
fi
if [[ -n "${TARGET_COMPONENT_CKPT:-}" && "${TARGET_COMPONENT_CKPT}" != "${CANONICAL_TARGET_CKPT}" ]]; then
  echo "[v53-smoke:error] inherited TARGET_COMPONENT_CKPT violates the V5 Target3D contract: ${TARGET_COMPONENT_CKPT}" >&2
  exit 2
fi

export BASE_CKPT="${CANONICAL_BASE_CKPT}"
export TARGET_COMPONENT_CKPT="${CANONICAL_TARGET_CKPT}"
export RESUME="${CANONICAL_BASE_CKPT}"
export MAX_STEPS=1000
export SAVE_EVERY=1000
export EVAL_EVERY=0
export TASK=libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam
export WANDB_ENABLED=false
export WANDB_MODE=offline
export TENSORBOARD_ENABLED=false

if [[ -d "${RUN_DIR}" ]] && find "${RUN_DIR}" -mindepth 1 -print -quit | grep -q .; then
  echo "[v53-smoke:error] refusing non-empty run directory: ${RUN_DIR}" >&2
  echo "[v53-smoke:error] increment the controlled revision suffix." >&2
  exit 2
fi

exec bash "${SCRIPT_DIR}/run_target3d_v51_residual_identity_smoke_libero.sh" \
  resume="${CANONICAL_BASE_CKPT}" \
  target_component_resume="${CANONICAL_TARGET_CKPT}" \
  output_dir="${RUN_DIR}" \
  max_steps=1000 \
  save_every=1000 \
  batch_size=6 \
  gradient_accumulation_steps=1 \
  lr_scheduler_type=constant \
  warmup_steps=50 \
  target_action_learning_rate=1.0e-4 \
  model.target_module.target_action_utility_enabled=false \
  model.target_module.target_action_utility_weight=0.0 \
  model.target_module.target_action_advantage_weight=1.0 \
  model.target_module.target_action_shuffled_every=1 \
  model.target_module.target_action_shuffled_batch_size=1 \
  model.target_module.target_action_shuffled_weight=1.0 \
  model.target_module.target_action_conditional_minus_null_enabled=true \
  model.target_module.target_action_detach_target_condition=true \
  model.target_module.target_action_global_masked_mean_enabled=true
