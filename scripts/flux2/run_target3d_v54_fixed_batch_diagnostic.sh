#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
RUN_ROOT="${RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/target3d/libero}"
BASE_CKPT="${BASE_CKPT:-${RUN_ROOT}/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt}"
TARGET_COMPONENT_CKPT="${TARGET_COMPONENT_CKPT:-${RUN_ROOT}/target3d-v5-joint-libero-formal-s42-r1/checkpoints/weights/step_030000.pt}"
DIAG_STEPS="${DIAG_STEPS:-100}"
DIAG_BATCH_SIZE="${DIAG_BATCH_SIZE:-6}"
DIAG_TASK="${DIAG_TASK:-libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam}"
DIAG_OUTPUT="${DIAG_OUTPUT:-/tmp/target3d-v54-fixed-overfit-b${DIAG_BATCH_SIZE}}"
DIAG_FREEZE_TARGET_CONDITION="${DIAG_FREEZE_TARGET_CONDITION:-true}"
DIAG_REFINEMENT_INPUT_NORMALIZATION="${DIAG_REFINEMENT_INPUT_NORMALIZATION:-false}"
DIAG_MULTI_POINT_TEACHER="${DIAG_MULTI_POINT_TEACHER:-false}"
DIAG_SHUFFLED_EVERY="${DIAG_SHUFFLED_EVERY:-0}"
DIAG_COUNTERFACTUAL_DECOMPOSITION="${DIAG_COUNTERFACTUAL_DECOMPOSITION:-false}"
DIAG_LOCAL_REFERENCE_PROBE="${DIAG_LOCAL_REFERENCE_PROBE:-false}"
DIAG_GEOMETRY_CONTRAST="${DIAG_GEOMETRY_CONTRAST:-false}"
DIAG_REQUIRE_TRIANGULATED_REFERENCE="${DIAG_REQUIRE_TRIANGULATED_REFERENCE:-false}"


DIAG_TOTAL_TRUST_RADIUS="${DIAG_TOTAL_TRUST_RADIUS-}"
DIAG_TEACHER_SET_LOSS_WEIGHT="${DIAG_TEACHER_SET_LOSS_WEIGHT-}"
DIAG_REPEAT_FIRST_BATCH="${DIAG_REPEAT_FIRST_BATCH:-true}"

DIAG_FIXED_RNG_SEED="${DIAG_FIXED_RNG_SEED-424242}"
DIAG_TARGET_ACTION_LR="${DIAG_TARGET_ACTION_LR:-1.0e-3}"
DIAG_TARGET_LR="${DIAG_TARGET_LR:-1.0e-4}"
DIAG_ACTION_ON_WEIGHT="${DIAG_ACTION_ON_WEIGHT:-1.0}"
DIAG_ACTION_ADVANTAGE_WEIGHT="${DIAG_ACTION_ADVANTAGE_WEIGHT:-0.0}"
DIAG_ACTION_SHUFFLED_WEIGHT="${DIAG_ACTION_SHUFFLED_WEIGHT:-0.0}"
DIAG_ACTION_SHUFFLED_OBJECTIVE="${DIAG_ACTION_SHUFFLED_OBJECTIVE:-fallback}"
DIAG_ACTION_RESIDUAL_L2_WEIGHT="${DIAG_ACTION_RESIDUAL_L2_WEIGHT:-1.0e-4}"
DIAG_LOG_EVERY="${DIAG_LOG_EVERY:-1}"
DIAG_LOG_WINDOW_AGGREGATION="${DIAG_LOG_WINDOW_AGGREGATION:-false}"
DIAG_NUM_WORKERS="${DIAG_NUM_WORKERS:-0}"
DIAG_SKIP_FINAL_CHECKPOINT="${DIAG_SKIP_FINAL_CHECKPOINT:-true}"
DIAG_SAVE_EVERY="${DIAG_SAVE_EVERY:-0}"

for required in "${PYTHON_BIN}" "${BASE_CKPT}" "${TARGET_COMPONENT_CKPT}"; do
  if [[ ! -e "${required}" ]]; then
    echo "[v54-fixed-batch:error] missing required path: ${required}" >&2
    exit 2
  fi
done
if [[ ! "${DIAG_OUTPUT}" == /tmp/target3d-* ]]; then
  echo "[v54-fixed-batch:error] diagnostic output must stay under /tmp/target3d-*" >&2
  exit 2
fi
EXTRA_MODEL_OVERRIDES=()
if [[ -n "${DIAG_TOTAL_TRUST_RADIUS}" ]]; then
  if [[ ! "${DIAG_TOTAL_TRUST_RADIUS}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] \
    || ! awk -v value="${DIAG_TOTAL_TRUST_RADIUS}" 'BEGIN { exit !(value > 0) }'; then
    echo "[v54-fixed-batch:error] DIAG_TOTAL_TRUST_RADIUS must be a positive finite number" >&2
    exit 2
  fi
  EXTRA_MODEL_OVERRIDES+=(
    "model.target_module.total_trust_radius=${DIAG_TOTAL_TRUST_RADIUS}"
  )
fi
if [[ -n "${DIAG_TEACHER_SET_LOSS_WEIGHT}" ]]; then
  if [[ ! "${DIAG_TEACHER_SET_LOSS_WEIGHT}" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$ ]] \
    || ! awk -v value="${DIAG_TEACHER_SET_LOSS_WEIGHT}" 'BEGIN { exit !(value > 0) }'; then
    echo "[v54-fixed-batch:error] DIAG_TEACHER_SET_LOSS_WEIGHT must be a positive finite number" >&2
    exit 2
  fi
  EXTRA_MODEL_OVERRIDES+=(
    "model.target_module.loss_weights.teacher_reference_set_matching=${DIAG_TEACHER_SET_LOSS_WEIGHT}"
  )
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  echo "[v54-fixed-batch:error] exactly one CUDA device must be visible" >&2
  exit 2
fi
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1


export COLUMNS="${COLUMNS:-500}"
if [[ "${DIAG_REPEAT_FIRST_BATCH}" == "true" ]]; then
  export IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH=1
else
  unset IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH || true
fi
if [[ -n "${DIAG_FIXED_RNG_SEED}" ]]; then
  export IMAGEWAM_DEBUG_FIXED_RNG_SEED="${DIAG_FIXED_RNG_SEED}"
else
  unset IMAGEWAM_DEBUG_FIXED_RNG_SEED || true
fi
case "${DIAG_SKIP_FINAL_CHECKPOINT}" in
  true)
    export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1
    ;;
  false)
    unset IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT || true
    ;;
  *)
    echo "[v54-fixed-batch:error] DIAG_SKIP_FINAL_CHECKPOINT must be true or false" >&2
    exit 2
    ;;
esac

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" scripts/train.py \
  task="${DIAG_TASK}" \
  model.flux2_src_path="${FLUX2_SRC}" \
  model.flux2_model_path="${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  model.ae_model_path="${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors" \
  model.qwen3_model_spec="${MODEL_ROOT}/qwen/Qwen3-4B" \
  model.action_dit_pretrained_path="${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt" \
  data.train.qwen_text_cache_dir="${DATA_ROOT}/flux2_qwen3_cache_4b_len512" \
  data.train.processor.mask_sidecar_dir="${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged" \
  data.train.processor.geometry_sidecar_dir="${DATA_ROOT}/libero_target_geometry_v1_pseudo" \
  data.train.pretrained_norm_stats="${RUN_ROOT}/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json" \
  "data.train.dataset_dirs=[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]" \
  resume="${BASE_CKPT}" \
  target_component_resume="${TARGET_COMPONENT_CKPT}" \
  output_dir="${DIAG_OUTPUT}" \
  max_steps="${DIAG_STEPS}" \
  batch_size="${DIAG_BATCH_SIZE}" \
  num_workers="${DIAG_NUM_WORKERS}" \
  prefetch_factor=1 \
  gradient_accumulation_steps=1 \
  log_every="${DIAG_LOG_EVERY}" \
  log_window_aggregation_enabled="${DIAG_LOG_WINDOW_AGGREGATION}" \
  save_every="${DIAG_SAVE_EVERY}" \
  eval_every=0 \
  lr_scheduler_type=constant \
  warmup_steps=0 \
  target_action_learning_rate="${DIAG_TARGET_ACTION_LR}" \
  target_learning_rate="${DIAG_TARGET_LR}" \
  wandb.enabled=false \
  wandb.mode=offline \
  tensorboard.enabled=false \
  ++model.target_module.target_action_freeze_base=true \
  ++model.target_module.target_action_freeze_target_condition="${DIAG_FREEZE_TARGET_CONDITION}" \
  model.target_module.refinement_input_normalization_enabled="${DIAG_REFINEMENT_INPUT_NORMALIZATION}" \
  model.target_module.teacher_visual_hull_multi_point_enabled="${DIAG_MULTI_POINT_TEACHER}" \
  model.target_module.target_action_conditional_minus_null_enabled=true \
  model.target_module.target_action_geometry_contrast_enabled="${DIAG_GEOMETRY_CONTRAST}" \
  model.target_module.target_action_require_triangulated_reference="${DIAG_REQUIRE_TRIANGULATED_REFERENCE}" \
  ++model.target_module.target_action_residual_math_version=fp32_delta_v2 \
  model.target_module.target_action_detach_target_condition=true \
  model.target_module.target_action_global_masked_mean_enabled=true \
  model.target_module.target_action_supervision_scope=geometry_valid \
  model.target_module.target_action_on_weight="${DIAG_ACTION_ON_WEIGHT}" \
  model.target_module.target_action_advantage_weight="${DIAG_ACTION_ADVANTAGE_WEIGHT}" \
  model.target_module.target_action_shuffled_every="${DIAG_SHUFFLED_EVERY}" \
  model.target_module.target_action_counterfactual_decomposition_enabled="${DIAG_COUNTERFACTUAL_DECOMPOSITION}" \
  model.target_module.target_action_local_reference_probe_enabled="${DIAG_LOCAL_REFERENCE_PROBE}" \
  model.target_module.target_action_shuffled_objective="${DIAG_ACTION_SHUFFLED_OBJECTIVE}" \
  model.target_module.target_action_shuffled_weight="${DIAG_ACTION_SHUFFLED_WEIGHT}" \
  model.target_module.target_action_low_bypass_weight=0.0 \
  model.target_module.target_action_invalid_bypass_weight=0.0 \
  model.target_module.target_action_utility_enabled=false \
  model.target_module.target_action_utility_weight=0.0 \
  model.target_module.target_action_residual_l2_weight="${DIAG_ACTION_RESIDUAL_L2_WEIGHT}" \
  "${EXTRA_MODEL_OVERRIDES[@]}"
