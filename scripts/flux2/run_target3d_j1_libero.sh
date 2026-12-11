#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"
target3d_init "${SCRIPT_DIR}/../.."

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
LIBERO_SPATIAL_DIR="${LIBERO_SPATIAL_DIR:-${DATA_ROOT}/libero_spatial_no_noops_lerobot}"
LIBERO_OBJECT_DIR="${LIBERO_OBJECT_DIR:-${DATA_ROOT}/libero_object_no_noops_lerobot}"
LIBERO_GOAL_DIR="${LIBERO_GOAL_DIR:-${DATA_ROOT}/libero_goal_no_noops_lerobot}"
LIBERO_10_DIR="${LIBERO_10_DIR:-${DATA_ROOT}/libero_10_no_noops_lerobot}"
QWEN_CACHE_MIN_FILES="${QWEN_CACHE_MIN_FILES:-40}"
export OUTPUT_ROOT LIBERO_SPATIAL_DIR LIBERO_OBJECT_DIR LIBERO_GOAL_DIR LIBERO_10_DIR
export MASK_SIDECAR_DIR QWEN_CACHE_MIN_FILES

if [[ -v REQUIRE_PSEUDO_DEPTH ]] &&
   ! target3d_is_true "${REQUIRE_PSEUDO_DEPTH}"; then
  target3d_die "J1 full target3d requires pseudo-depth; REQUIRE_PSEUDO_DEPTH=false is not allowed."
fi
REQUIRE_PSEUDO_DEPTH=true
export REQUIRE_PSEUDO_DEPTH

target3d_suite_paths_preflight libero
target3d_preflight libero 8
target3d_train \
  libero \
  "${TASK:-libero_flux2_klein_4b_target3d_imagewam}" \
  8 \
  "${RUN_ID:-j1-libero-full-seed${SEED:-42}}" \
  "${SEED:-42}" \
  "${MAX_STEPS:-30000}" \
  "save_every=${SAVE_EVERY:-1000}" \
  "eval_every=${EVAL_EVERY:-500}" \
  "keep_latest_state_only=true" \
  "$@"
