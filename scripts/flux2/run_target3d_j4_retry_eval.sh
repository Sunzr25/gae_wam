#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"
target3d_init "${SCRIPT_DIR}/../.."

SUITE="${SUITE:-libero}"
J4_ACTION="${J4_ACTION:-eval}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
if [ "${SUITE}" = "libero" ]; then
  TASK="${TASK:-libero_flux2_klein_4b_target3d_imagewam}"
  LIBERO_SPATIAL_DIR="${LIBERO_SPATIAL_DIR:-${DATA_ROOT}/libero_spatial_no_noops_lerobot}"
  LIBERO_OBJECT_DIR="${LIBERO_OBJECT_DIR:-${DATA_ROOT}/libero_object_no_noops_lerobot}"
  LIBERO_GOAL_DIR="${LIBERO_GOAL_DIR:-${DATA_ROOT}/libero_goal_no_noops_lerobot}"
  LIBERO_10_DIR="${LIBERO_10_DIR:-${DATA_ROOT}/libero_10_no_noops_lerobot}"
  QWEN_CACHE_MIN_FILES="${QWEN_CACHE_MIN_FILES:-40}"
else
  TASK="${TASK:-robotwin_flux2_klein_4b_target3d_imagewam}"
  ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin2.0}"
  NONIDLE_FILTER_PATH="${NONIDLE_FILTER_PATH:-${ROBOTWIN_ROOT}/nonidle_ranges.json}"
fi
export OUTPUT_ROOT LIBERO_SPATIAL_DIR LIBERO_OBJECT_DIR LIBERO_GOAL_DIR LIBERO_10_DIR
export ROBOTWIN_ROOT NONIDLE_FILTER_PATH QWEN_CACHE_MIN_FILES

expected_gpus=8
if [ "${J4_ACTION}" = "eval" ]; then
  expected_gpus="${NUM_GPUS:-8}"
fi
target3d_preflight "${SUITE}" "${expected_gpus}"

case "${J4_ACTION}" in
  retry)
    target3d_suite_paths_preflight "${SUITE}"
    if [ -z "${RESUME:-}" ] || [ "${RESUME}" = "null" ]; then
      target3d_die "J4_ACTION=retry requires RESUME=<training-state-dir-or-weights-file>."
    fi
    if [ "${RETRY_ATTEMPT:-1}" -ne 1 ]; then
      target3d_die "J4 permits one explicit retry only; RETRY_ATTEMPT must be 1."
    fi
    target3d_train \
      "${SUITE}" \
      "${TASK}" \
      8 \
      "${RUN_ID:-j4-${SUITE}-retry-seed${SEED:-42}}" \
      "${SEED:-42}" \
      "${MAX_STEPS:-30000}" \
      "save_every=${SAVE_EVERY:-1000}" \
      "eval_every=${EVAL_EVERY:-500}" \
      "$@"
    ;;
  eval)
    target3d_require_file CKPT_PATH
    target3d_require_file DATASET_STATS_PATH
    if [ "${SUITE}" = "libero" ]; then
      eval_script="scripts/flux2/run_eval_flux2_libero.sh"
      eval_overrides=(
        "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
        "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
      )
      eval_env=(
        "NUM_GPUS=${NUM_GPUS:-8}"
        "NUM_TRIALS=${NUM_TRIALS:-10}"
        "TASK_SUITE_NAMES=${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
      )
    else
      eval_script="scripts/flux2/run_eval_flux2_robotwin.sh"
      eval_overrides=(
        "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
        "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
        "data.val.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
        "data.val.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
        "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      )
      eval_env=(
        "NUM_GPUS=${NUM_GPUS:-8}"
        "EVAL_NUM_EPISODES=${EVAL_NUM_EPISODES:-100}"
      )
    fi
    target3d_run_or_plan \
      "j4/${SUITE}/eval" \
      env \
      "TASK=${TASK}" \
      "CKPT_PATH=${CKPT_PATH}" \
      "DATASET_STATS_PATH=${DATASET_STATS_PATH}" \
      "QWEN_CACHE_DIR=${QWEN_CACHE_DIR}" \
      "${eval_env[@]}" \
      bash "${eval_script}" \
      "${eval_overrides[@]}" \
      "$@"
    ;;
  *)
    target3d_die "J4_ACTION must be eval or retry, got ${J4_ACTION}."
    ;;
esac
