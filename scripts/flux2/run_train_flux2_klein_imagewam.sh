#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

GPU_PER_NODE="${GPU_PER_NODE:-8}"
TASK_TYPE="${TASK_TYPE:-robotwin}"
FLUX2_VARIANT="${FLUX2_VARIANT:-4b}"
ZERO_STAGE="${ZERO_STAGE:-1}"
PRECOMPUTE_QWEN3_CACHE="${PRECOMPUTE_QWEN3_CACHE:-false}"
QWEN_MASTER_ADDR="${QWEN_MASTER_ADDR:-127.0.0.1}"
QWEN_MASTER_PORT="${QWEN_MASTER_PORT:-29610}"
USE_CLEAN_ROBOTWIN="${USE_CLEAN_ROBOTWIN:-false}"
VALIDATE_QWEN3_CACHE="${VALIDATE_QWEN3_CACHE:-true}"
PREPARE_ONLY="${PREPARE_ONLY:-false}"
MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_AE_MODEL_PATH

case "${FLUX2_VARIANT}" in
  4b)
    MODEL_CONFIG="configs/model/imagewam_flux2_klein_4b_base.yaml"
    TASK_SUFFIX="flux2_klein_4b_base_imagewam"
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-Qwen/Qwen3-4B}"
    FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
    ;;
  9b)
    MODEL_CONFIG="configs/model/imagewam_flux2_klein_9b_base.yaml"
    TASK_SUFFIX="flux2_klein_9b_base_imagewam"
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-Qwen/Qwen3-8B}"
    FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-9B/flux-2-klein-base-9b.safetensors}"
    ;;
  *) echo "Invalid FLUX2_VARIANT=${FLUX2_VARIANT}; expected 4b or 9b" >&2; exit 1 ;;
esac
export FLUX2_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC ZERO_STAGE

case "${TASK_TYPE}" in
  libero)
    imagewam_require_env DATA_ROOT
    ACTION_DIM=7
    TASK_NAME="libero_${TASK_SUFFIX}"
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_${FLUX2_VARIANT}_len512}"
    QWEN_CACHE_COMPACT="${QWEN_CACHE_COMPACT:-false}"
    LIBERO_DATASET_DIRS=(
      "${DATA_ROOT}/libero_spatial_no_noops_lerobot"
      "${DATA_ROOT}/libero_object_no_noops_lerobot"
      "${DATA_ROOT}/libero_goal_no_noops_lerobot"
      "${DATA_ROOT}/libero_10_no_noops_lerobot"
    )
    DATASET_OVERRIDES=(
      "data.train.dataset_dirs=[${LIBERO_DATASET_DIRS[0]},${LIBERO_DATASET_DIRS[1]},${LIBERO_DATASET_DIRS[2]},${LIBERO_DATASET_DIRS[3]}]"
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      "data.train.qwen_context_len=512"
      "data.train.qwen_text_cache_format=qwen3_flux2"
      "model.qwen_context_len=512"
    )
    QWEN_VALIDATION_ARGS=()
    for dataset_dir in "${LIBERO_DATASET_DIRS[@]}"; do
      QWEN_VALIDATION_ARGS+=(--dataset-root "${dataset_dir}")
    done
    ;;
  robotwin)
    ACTION_DIM=14
    TASK_NAME="robotwin_${TASK_SUFFIX}"
    if [ "${USE_CLEAN_ROBOTWIN}" = "true" ]; then
      TASK_NAME="${TASK_NAME/_imagewam/_clean_imagewam}"
    elif [ "${USE_CLEAN_ROBOTWIN}" != "false" ]; then
      echo "Invalid USE_CLEAN_ROBOTWIN=${USE_CLEAN_ROBOTWIN}; expected true or false" >&2
      exit 1
    fi
    ROBOTWIN_PROTOCOL="$([ "${USE_CLEAN_ROBOTWIN}" = "true" ] && echo clean || echo full)"
    ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/data/robotwin2.0/robotwin_unified}"
    ROBOTWIN_PREP_ROOT="${ROBOTWIN_PREP_ROOT:-$(dirname "${ROBOTWIN_ROOT}")/imagewam_prepared}"
    ROBOTWIN_STATS_PATH="${ROBOTWIN_STATS_PATH:-${ROBOTWIN_PREP_ROOT}/dataset_stats_${ROBOTWIN_PROTOCOL}.json}"
    ROBOTWIN_TRAIN_INDEX_CACHE="${ROBOTWIN_TRAIN_INDEX_CACHE:-${ROBOTWIN_PREP_ROOT}/lerobot_v3_index_${ROBOTWIN_PROTOCOL}_train.json}"
    ROBOTWIN_VAL_INDEX_CACHE="${ROBOTWIN_VAL_INDEX_CACHE:-${ROBOTWIN_PREP_ROOT}/lerobot_v3_index_${ROBOTWIN_PROTOCOL}_val.json}"
    ROBOTWIN_PROMPT_MANIFEST="${ROBOTWIN_PROMPT_MANIFEST:-${ROBOTWIN_PREP_ROOT}/qwen_prompts_${ROBOTWIN_PROTOCOL}_len512.json}"
    if [ "${AUTO_PREPARE_ROBOTWIN:-true}" = "true" ]; then
      imagewam_run imagewam_python scripts/data/prepare_robotwin2_imagewam.py \
        --dataset-root "${ROBOTWIN_ROOT}" \
        --output-dir "${ROBOTWIN_PREP_ROOT}" \
        --protocol "${ROBOTWIN_PROTOCOL}" \
        --qwen-context-len 512
    fi
    for required_path in \
      "${ROBOTWIN_STATS_PATH}" \
      "${ROBOTWIN_TRAIN_INDEX_CACHE}" \
      "${ROBOTWIN_VAL_INDEX_CACHE}" \
      "${ROBOTWIN_PROMPT_MANIFEST}"; do
      if [ ! -f "${required_path}" ] && [ "${DRY_RUN:-false}" != "true" ]; then
        echo "Missing RoboTwin preparation artifact: ${required_path}" >&2
        exit 2
      fi
    done
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${ROBOTWIN_ROOT}/flux2_qwen3_cache_${FLUX2_VARIANT}_len512}"
    QWEN_CACHE_COMPACT="${QWEN_CACHE_COMPACT:-true}"
    DATASET_OVERRIDES=(
      "data.train.dataset_dirs=[${ROBOTWIN_ROOT}]"
      "data.val.dataset_dirs=[${ROBOTWIN_ROOT}]"
      "data.train.lerobot_backend=v3"
      "data.val.lerobot_backend=v3"
      "data.train.lerobot_v3_index_cache=${ROBOTWIN_TRAIN_INDEX_CACHE}"
      "data.val.lerobot_v3_index_cache=${ROBOTWIN_VAL_INDEX_CACHE}"
      "data.train.lerobot_v3_video_backend=${ROBOTWIN_VIDEO_BACKEND:-pyav}"
      "data.val.lerobot_v3_video_backend=${ROBOTWIN_VIDEO_BACKEND:-pyav}"
      "data.train.lerobot_tolerance_s=${ROBOTWIN_TOLERANCE_S:-0.04}"
      "data.val.lerobot_tolerance_s=${ROBOTWIN_TOLERANCE_S:-0.04}"
      "data.train.pretrained_norm_stats=${ROBOTWIN_STATS_PATH}"
      "data.val.pretrained_norm_stats=${ROBOTWIN_STATS_PATH}"
      "data.train.nonidle_filter_path=null"
      "data.val.nonidle_filter_path=null"
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      "data.train.qwen_context_len=512"
      "data.val.qwen_context_len=512"
      "data.train.qwen_text_cache_format=qwen3_flux2"
      "data.val.qwen_text_cache_format=qwen3_flux2"
      "model.qwen_context_len=512"
      "model.proprio_dim=14"
    )
    QWEN_VALIDATION_ARGS=(--prompt-manifest "${ROBOTWIN_PROMPT_MANIFEST}")
    ;;
  *) echo "Invalid TASK_TYPE=${TASK_TYPE}; expected libero or robotwin" >&2; exit 1 ;;
esac


TASK_NAME="${TASK_NAME_OVERRIDE:-${TASK_NAME}}"

ACTION_INIT="${ACTION_INIT:-checkpoints/action_dit_flux2_${FLUX2_VARIANT}_${TASK_TYPE}_init.pt}"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"

imagewam_print_config TASK_TYPE TASK_NAME FLUX2_VARIANT DATA_ROOT ROBOTWIN_ROOT ROBOTWIN_PREP_ROOT FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH QWEN_CACHE_DIR QWEN_MASTER_ADDR QWEN_MASTER_PORT ACTION_INIT

if [ "${REBUILD_ACTION_INIT:-false}" = "true" ] || [ ! -f "${ACTION_INIT}" ]; then
  imagewam_run imagewam_python scripts/flux2/preprocess_action_dit_flux2.py \
    --model-config "${MODEL_CONFIG}" \
    --flux2-src-path "${FLUX2_SRC}" \
    --flux2-model-path "${FLUX2_MODEL_PATH}" \
    --variant "klein-base-${FLUX2_VARIANT}" \
    --action-dim "${ACTION_DIM}" \
    --output "${ACTION_INIT}" \
    --apply-alpha-scaling true
fi

if [ "${PRECOMPUTE_QWEN3_CACHE}" = "true" ]; then
  imagewam_run "${PYTHON_BIN:-python}" -m torch.distributed.run \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="${QWEN_MASTER_ADDR}" \
    --master_port="${QWEN_MASTER_PORT}" \
    --nproc_per_node="${GPU_PER_NODE}" \
    scripts/flux2/precompute_flux2_qwen3_embeds.py \
    task="${TASK_NAME}" \
    qwen_cache_batch_size="${QWEN_CACHE_BATCH_SIZE:-16}" \
    qwen_cache_save_workers="${QWEN_CACHE_SAVE_WORKERS:-4}" \
    qwen_cache_overwrite="${QWEN_CACHE_OVERWRITE:-false}" \
    qwen_cache_compact="${QWEN_CACHE_COMPACT}" \
    model.variant="klein-base-${FLUX2_VARIANT}" \
    model.qwen3_model_spec="${FLUX2_QWEN3_MODEL_SPEC}" \
    flux2_qwen3_model_spec="${FLUX2_QWEN3_MODEL_SPEC}" \
    "${DATASET_OVERRIDES[@]}"
fi

if [ "${VALIDATE_QWEN3_CACHE}" = "true" ] && [ "${DRY_RUN:-false}" != "true" ]; then
  imagewam_run imagewam_python scripts/flux2/validate_qwen3_cache.py \
    --cache-dir "${QWEN_CACHE_DIR}" \
    --context-len 512 \
    --hidden-dim "$([ "${FLUX2_VARIANT}" = "4b" ] && echo 7680 || echo 12288)" \
    --validate-payloads "${QWEN_VALIDATE_PAYLOADS:-8}" \
    "${QWEN_VALIDATION_ARGS[@]}"
fi

if [ "${PREPARE_ONLY}" = "true" ]; then
  echo "[ready] Preparation completed; PREPARE_ONLY=true, training was not launched."
  exit 0
fi

COMMON_OVERRIDES=(
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}"
  "model.action_dit_pretrained_path=${ACTION_INIT}"
)

TASK="${TASK_NAME}" imagewam_run bash scripts/flux2/train_flux2_klein_imagewam.sh "${GPU_PER_NODE}" \
  "${DATASET_OVERRIDES[@]}" \
  "${COMMON_OVERRIDES[@]}" \
  "$@"
