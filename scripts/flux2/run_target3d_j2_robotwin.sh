#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"
target3d_init "${SCRIPT_DIR}/../.."

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-$(dirname "${DATA_ROOT}")/robotwin2.0}"
ROBOTWIN_PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${ROBOTWIN_PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${ROBOTWIN_PREP_ROOT}/robotwin_native_target_masks_clean_v1}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${ROBOTWIN_PREP_ROOT}/robotwin_target_geometry_clean_v1}"
PRETRAINED_NORM_STATS="${PRETRAINED_NORM_STATS:-${ROBOTWIN_PREP_ROOT}/dataset_stats_clean.json}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt}"
ROBOTWIN_TRAIN_INDEX_CACHE="${ROBOTWIN_TRAIN_INDEX_CACHE:-${ROBOTWIN_PREP_ROOT}/lerobot_v3_index_clean_train.json}"
ROBOTWIN_VAL_INDEX_CACHE="${ROBOTWIN_VAL_INDEX_CACHE:-${ROBOTWIN_PREP_ROOT}/lerobot_v3_index_clean_val.json}"
NONIDLE_FILTER_PATH="${NONIDLE_FILTER_PATH:-}"
REQUIRE_PSEUDO_DEPTH="${REQUIRE_PSEUDO_DEPTH:-false}"
export OUTPUT_ROOT ROBOTWIN_DATA_ROOT ROBOTWIN_PREP_ROOT ROBOTWIN_ROOT
export QWEN_CACHE_DIR MASK_SIDECAR_DIR GEOMETRY_SIDECAR_DIR
export PRETRAINED_NORM_STATS ACTION_INIT NONIDLE_FILTER_PATH
export ROBOTWIN_TRAIN_INDEX_CACHE ROBOTWIN_VAL_INDEX_CACHE
export REQUIRE_PSEUDO_DEPTH

target3d_require_file ROBOTWIN_TRAIN_INDEX_CACHE
target3d_require_file ROBOTWIN_VAL_INDEX_CACHE
if ! target3d_is_true "${SKIP_ROBOTWIN_READINESS_PREFLIGHT:-false}"; then
  ROBOTWIN_REQUIRED_GATES=training \
  ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}" \
  MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR}" \
  GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR}" \
  ROBOTWIN_READINESS_REPORT="${ROBOTWIN_READINESS_REPORT:-${REPO_ROOT}/artifacts/readiness/robotwin2_target3d_training_latest.json}" \
    bash scripts/setup/run_robotwin2_target3d_readiness.sh
else
  echo "[target3d:warning] RoboTwin strict sidecar readiness audit was explicitly skipped." >&2
fi
target3d_suite_paths_preflight robotwin
target3d_preflight robotwin 8
target3d_train \
  robotwin \
  "${TASK:-robotwin_flux2_klein_4b_target3d_clean_imagewam}" \
  8 \
  "${RUN_ID:-j2-robotwin-clean-seed${SEED:-42}}" \
  "${SEED:-42}" \
  "${MAX_STEPS:-30000}" \
  "save_every=${SAVE_EVERY:-2000}" \
  "eval_every=${EVAL_EVERY:-0}" \
  "keep_latest_state_only=true" \
  "data.train.lerobot_v3_index_cache=${ROBOTWIN_TRAIN_INDEX_CACHE}" \
  "data.val.lerobot_v3_index_cache=${ROBOTWIN_VAL_INDEX_CACHE}" \
  "wandb.enabled=${WANDB_ENABLED:-false}" \
  "tensorboard.enabled=${TENSORBOARD_ENABLED:-false}" \
  "$@"
