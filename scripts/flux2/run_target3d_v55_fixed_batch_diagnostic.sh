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
TARGET_COMPONENT_CKPT="${TARGET_COMPONENT_CKPT:-${RUN_ROOT}/target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1/checkpoints/weights/step_001000.pt}"

V55_TASK="libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
DIAG_TASK="${DIAG_TASK:-${V55_TASK}}"
DIAG_STEPS="${DIAG_STEPS:-20}"
DIAG_BATCH_SIZE="${DIAG_BATCH_SIZE:-6}"
DIAG_OUTPUT="${DIAG_OUTPUT:-/tmp/target3d-v55-fixed-overfit-b${DIAG_BATCH_SIZE}-s${DIAG_STEPS}}"
DIAG_PLAN_ONLY="${DIAG_PLAN_ONLY:-false}"
DIAG_FIXED_RNG_SEED="${DIAG_FIXED_RNG_SEED:-424242}"
DIAG_TARGET_ACTION_LR="${DIAG_TARGET_ACTION_LR:-1.0e-3}"
DIAG_TARGET_LR="${DIAG_TARGET_LR:-1.0e-4}"
DIAG_NUM_WORKERS="${DIAG_NUM_WORKERS:-0}"


DIAG_XYZ_FIT_WEIGHT="${DIAG_XYZ_FIT_WEIGHT:-1.0}"
DIAG_XYZ_ON_WEIGHT="${DIAG_XYZ_ON_WEIGHT:-0.25}"
DIAG_ACTION_ADVANTAGE_WEIGHT="${DIAG_ACTION_ADVANTAGE_WEIGHT:-0.20}"
DIAG_ACTION_SHUFFLED_WEIGHT="${DIAG_ACTION_SHUFFLED_WEIGHT:-0.10}"
DIAG_XYZ_PAIR_RANKING_WEIGHT="${DIAG_XYZ_PAIR_RANKING_WEIGHT:-0.25}"
DIAG_XYZ_LOCAL_REFERENCE_WEIGHT="${DIAG_XYZ_LOCAL_REFERENCE_WEIGHT:-0.10}"
DIAG_XYZ_QUALITY_FLOOR="${DIAG_XYZ_QUALITY_FLOOR:-0.25}"
DIAG_TEACHER_SET_LOSS_WEIGHT="${DIAG_TEACHER_SET_LOSS_WEIGHT:-0.01}"


DIAG_TEMPORAL_CURRENT_ONLY_FRACTION="${DIAG_TEMPORAL_CURRENT_ONLY_FRACTION:-0.15}"
DIAG_TEMPORAL_BOTH_VALID_FRACTION="${DIAG_TEMPORAL_BOTH_VALID_FRACTION:-0.20}"
DIAG_TEMPORAL_BRIDGE_FRACTION="${DIAG_TEMPORAL_BRIDGE_FRACTION:-0.65}"
DIAG_TEMPORAL_HISTORY_AGE="${DIAG_TEMPORAL_HISTORY_AGE:-1.0}"

fail() {
  echo "[v55-fixed-batch:error] $*" >&2
  exit 2
}

if [[ "$#" -ne 0 ]]; then
  fail "positional arguments are not accepted"
fi
if [[ "${DIAG_TASK}" != "${V55_TASK}" ]]; then
  fail "DIAG_TASK must remain the audited V5.5 task: ${V55_TASK}"
fi
case "${DIAG_PLAN_ONLY}" in
  true|false) ;;
  *) fail "DIAG_PLAN_ONLY must be true or false" ;;
esac
if [[ ! "${DIAG_STEPS}" =~ ^[1-9][0-9]*$ ]] \
  || (( 10#${DIAG_STEPS} > 200 )); then
  fail "DIAG_STEPS must be an integer in [1,200]"
fi
if [[ ! "${DIAG_BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] \
  || (( 10#${DIAG_BATCH_SIZE} < 2 || 10#${DIAG_BATCH_SIZE} > 16 )); then
  fail "DIAG_BATCH_SIZE must be in [2,16] so shuffled supervision is active"
fi
if [[ ! "${DIAG_NUM_WORKERS}" =~ ^[0-9]+$ ]]; then
  fail "DIAG_NUM_WORKERS must be a non-negative integer"
fi
if [[ ! "${DIAG_FIXED_RNG_SEED}" =~ ^[0-9]+$ ]]; then
  fail "DIAG_FIXED_RNG_SEED must be a non-negative integer"
fi

NUMBER_RE='^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][-+]?[0-9]+)?$'
require_positive_number() {
  local name="$1"
  local value="${!name}"
  if [[ ! "${value}" =~ ${NUMBER_RE} ]] \
    || ! awk -v value="${value}" 'BEGIN { exit !(value > 0) }'; then
    fail "${name} must be a positive finite number"
  fi
}
require_open_fraction() {
  local name="$1"
  local value="${!name}"
  if [[ ! "${value}" =~ ${NUMBER_RE} ]] \
    || ! awk -v value="${value}" 'BEGIN { exit !(value > 0 && value < 1) }'; then
    fail "${name} must be strictly between zero and one"
  fi
}

for name in \
  DIAG_TARGET_ACTION_LR \
  DIAG_TARGET_LR \
  DIAG_XYZ_FIT_WEIGHT \
  DIAG_XYZ_ON_WEIGHT \
  DIAG_ACTION_ADVANTAGE_WEIGHT \
  DIAG_ACTION_SHUFFLED_WEIGHT \
  DIAG_XYZ_PAIR_RANKING_WEIGHT \
  DIAG_XYZ_LOCAL_REFERENCE_WEIGHT \
  DIAG_XYZ_QUALITY_FLOOR \
  DIAG_TEACHER_SET_LOSS_WEIGHT \
  DIAG_TEMPORAL_HISTORY_AGE; do
  require_positive_number "${name}"
done
if ! awk -v value="${DIAG_XYZ_QUALITY_FLOOR}" \
  'BEGIN { exit !(value <= 1) }'; then
  fail "DIAG_XYZ_QUALITY_FLOOR must be in (0,1]"
fi
for name in \
  DIAG_TEMPORAL_CURRENT_ONLY_FRACTION \
  DIAG_TEMPORAL_BOTH_VALID_FRACTION \
  DIAG_TEMPORAL_BRIDGE_FRACTION; do
  require_open_fraction "${name}"
done
if ! awk \
  -v current="${DIAG_TEMPORAL_CURRENT_ONLY_FRACTION}" \
  -v both="${DIAG_TEMPORAL_BOTH_VALID_FRACTION}" \
  -v bridge="${DIAG_TEMPORAL_BRIDGE_FRACTION}" \
  'BEGIN {
    sum = current + both + bridge;
    delta = sum - 1.0;
    if (delta < 0) delta = -delta;
    exit !(delta <= 1.0e-6);
  }'; then
  fail "temporal curriculum fractions must sum to one"
fi
if ! awk \
  -v steps="${DIAG_STEPS}" \
  -v batch="${DIAG_BATCH_SIZE}" \
  -v current="${DIAG_TEMPORAL_CURRENT_ONLY_FRACTION}" \
  -v both="${DIAG_TEMPORAL_BOTH_VALID_FRACTION}" \
  -v bridge="${DIAG_TEMPORAL_BRIDGE_FRACTION}" \
  'BEGIN {
    draws = steps * batch;
    exit !(draws * current >= 1 && draws * both >= 1 && draws * bridge >= 1);
  }'; then
  fail "step/batch budget gives fewer than one expected draw for a temporal state"
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
  fail "PYTHON_BIN is not executable: ${PYTHON_BIN}"
fi
for required_dir in \
  "${FLUX2_SRC}" \
  "${MODEL_ROOT}/qwen/Qwen3-4B" \
  "${DATA_ROOT}/flux2_qwen3_cache_4b_len512" \
  "${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged" \
  "${DATA_ROOT}/libero_target_geometry_v1_pseudo" \
  "${DATA_ROOT}/libero_spatial_no_noops_lerobot" \
  "${DATA_ROOT}/libero_object_no_noops_lerobot" \
  "${DATA_ROOT}/libero_goal_no_noops_lerobot" \
  "${DATA_ROOT}/libero_10_no_noops_lerobot"; do
  if [[ ! -d "${required_dir}" ]]; then
    fail "missing required directory: ${required_dir}"
  fi
done
for required_file in \
  "${BASE_CKPT}" \
  "${TARGET_COMPONENT_CKPT}" \
  "${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors" \
  "${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors" \
  "${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt" \
  "${RUN_ROOT}/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json"; do
  if [[ ! -f "${required_file}" ]]; then
    fail "missing required file: ${required_file}"
  fi
done

DIAG_OUTPUT="$(realpath -m -- "${DIAG_OUTPUT}")"
if [[ ! "${DIAG_OUTPUT}" == /tmp/target3d-v55-* ]]; then
  fail "DIAG_OUTPUT must resolve under /tmp/target3d-v55-*"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -z "${CUDA_VISIBLE_DEVICES}" || "${CUDA_VISIBLE_DEVICES}" == *,* ]]; then
  fail "exactly one CUDA device must be visible"
fi
if [[ "${WORLD_SIZE:-1}" != "1" ]]; then
  fail "WORLD_SIZE must be 1; this diagnostic does not support distributed launch"
fi

export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export COLUMNS="${COLUMNS:-500}"
export IMAGEWAM_DEBUG_REPEAT_FIRST_BATCH=1
export IMAGEWAM_DEBUG_FIXED_RNG_SEED="${DIAG_FIXED_RNG_SEED}"


export IMAGEWAM_DEBUG_FIXED_RNG_KEEP_TARGET_STEP=1
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1

TRAIN_OVERRIDES=(
  "task=${DIAG_TASK}"
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
  "model.ae_model_path=${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors"
  "model.qwen3_model_spec=${MODEL_ROOT}/qwen/Qwen3-4B"
  "model.action_dit_pretrained_path=${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt"
  "data.train.qwen_text_cache_dir=${DATA_ROOT}/flux2_qwen3_cache_4b_len512"
  "data.train.processor.mask_sidecar_dir=${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged"
  "data.train.processor.geometry_sidecar_dir=${DATA_ROOT}/libero_target_geometry_v1_pseudo"
  "data.train.pretrained_norm_stats=${RUN_ROOT}/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json"
  "data.train.dataset_dirs=[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
  "resume=${BASE_CKPT}"
  "target_component_resume=${TARGET_COMPONENT_CKPT}"
  "output_dir=${DIAG_OUTPUT}"
  "max_steps=${DIAG_STEPS}"
  "batch_size=${DIAG_BATCH_SIZE}"
  "num_workers=${DIAG_NUM_WORKERS}"
  "prefetch_factor=null"
  "gradient_accumulation_steps=1"
  "log_every=1"
  "log_window_aggregation_enabled=false"
  "save_every=0"
  "eval_every=0"
  "lr_scheduler_type=constant"
  "warmup_steps=0"
  "target_action_learning_rate=${DIAG_TARGET_ACTION_LR}"
  "target_learning_rate=${DIAG_TARGET_LR}"
  "wandb.enabled=false"
  "wandb.mode=offline"
  "tensorboard.enabled=false"
  "++model.target_module.target_action_freeze_base=true"
  "++model.target_module.target_action_freeze_target_condition=false"
  "model.target_module.target_action_interface=explicit_xyz_late_adapter_v1"
  "model.target_module.target_action_xyz_adapter_enabled=true"
  "model.target_module.target_action_xyz_use_target_tokens=false"
  "model.target_module.target_action_residual_enabled=false"
  "model.target_module.target_action_residual_cap_fraction=0.05"
  "model.target_module.target_kv_enabled=false"
  "model.target_module.target_film_enabled=false"
  "model.target_module.target_action_detach_target_condition=true"
  "model.target_module.target_action_require_triangulated_reference=true"
  "model.target_module.target_action_supervision_scope=geometry_valid"
  "model.target_module.target_action_xyz_continuous_quality_enabled=true"
  "model.target_module.target_action_xyz_quality_floor=${DIAG_XYZ_QUALITY_FLOOR}"
  "model.target_module.target_action_xyz_global_weighted_mean_enabled=true"
  "model.target_module.target_action_xyz_fit_weight=${DIAG_XYZ_FIT_WEIGHT}"
  "model.target_module.target_action_xyz_on_weight=${DIAG_XYZ_ON_WEIGHT}"
  "model.target_module.target_action_advantage_weight=${DIAG_ACTION_ADVANTAGE_WEIGHT}"
  "model.target_module.target_action_shuffled_every=1"
  "model.target_module.target_action_shuffled_objective=fallback"
  "model.target_module.target_action_shuffled_weight=${DIAG_ACTION_SHUFFLED_WEIGHT}"
  "model.target_module.target_action_xyz_pair_ranking_enabled=true"
  "model.target_module.target_action_xyz_pair_ranking_wrong_stop_gradient=true"
  "model.target_module.target_action_xyz_pair_ranking_weight=${DIAG_XYZ_PAIR_RANKING_WEIGHT}"
  "model.target_module.target_action_xyz_local_reference_training_enabled=true"
  "model.target_module.target_action_xyz_local_reference_offsets_m=[0.01,0.02,0.05]"
  "model.target_module.target_action_xyz_local_reference_weight=${DIAG_XYZ_LOCAL_REFERENCE_WEIGHT}"
  "model.target_module.teacher_reference_enabled=true"
  "model.target_module.semantic_reliability_enabled=true"
  "model.target_module.target_geometry_global_masked_mean_enabled=true"
  "model.target_module.teacher_visual_hull_multi_point_enabled=true"
  "model.target_module.loss_weights.teacher_reference_set_matching=${DIAG_TEACHER_SET_LOSS_WEIGHT}"
  "model.target_module.temporal_reference_mode=fuse"
  "model.target_module.temporal_state_augmentation_prob=0.0"
  "model.target_module.temporal_bridge_curriculum_enabled=true"
  "model.target_module.temporal_curriculum_current_only_fraction=${DIAG_TEMPORAL_CURRENT_ONLY_FRACTION}"
  "model.target_module.temporal_curriculum_both_valid_fraction=${DIAG_TEMPORAL_BOTH_VALID_FRACTION}"
  "model.target_module.temporal_curriculum_bridge_fraction=${DIAG_TEMPORAL_BRIDGE_FRACTION}"
  "model.target_module.temporal_curriculum_seed=${DIAG_FIXED_RNG_SEED}"
  "model.target_module.temporal_curriculum_history_age=${DIAG_TEMPORAL_HISTORY_AGE}"
  "model.target_module.temporal_history_confidence_enabled=true"
  "model.target_module.predict_future_tokens=false"
  "model.target_module.runtime_predict_future_tokens=false"
  "model.target_module.joint_target3d_stream_enabled=false"
  "model.target_module.joint_stream_runtime_enabled=false"
  "model.target_module.target_kv_pad_missing_future=false"
)


RUN_ENV=(
  env
  -u ACCELERATE_USE_DEEPSPEED
  -u DEEPSPEED_CONFIG_FILE
  -u LOCAL_RANK
  -u RANK
  -u WORLD_SIZE
  -u MASTER_ADDR
  -u MASTER_PORT
)

cd "${REPO_ROOT}"
if [[ "${DIAG_PLAN_ONLY}" == "true" ]]; then
  printf '[v55-fixed-batch:plan] task=%s steps=%s batch=%s output=%s deepspeed=disabled save_every=0 final_checkpoint=disabled\n' \
    "${DIAG_TASK}" "${DIAG_STEPS}" "${DIAG_BATCH_SIZE}" "${DIAG_OUTPUT}"
  printf '[v55-fixed-batch:plan] command:'
  printf ' %q' "${RUN_ENV[@]}" "${PYTHON_BIN}" scripts/train.py "${TRAIN_OVERRIDES[@]}"
  printf '\n'
  "${RUN_ENV[@]}" "${PYTHON_BIN}" scripts/train.py \
    --cfg job --resolve "${TRAIN_OVERRIDES[@]}" >/dev/null
  echo "[v55-fixed-batch:plan] Hydra composition validated; no training was started."
  exit 0
fi

echo "[v55-fixed-batch] starting short fixed-batch diagnostic: steps=${DIAG_STEPS} batch=${DIAG_BATCH_SIZE} output=${DIAG_OUTPUT}"
exec "${RUN_ENV[@]}" "${PYTHON_BIN}" scripts/train.py "${TRAIN_OVERRIDES[@]}"
