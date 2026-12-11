#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"
target3d_init "${SCRIPT_DIR}/../.."

SUITE="${SUITE:-libero}"
GPU_COUNT="${GPU_COUNT:-1}"
RUN_ID="${RUN_ID:-smoke-${SUITE}-seed${SEED:-42}}"
TASK="${TASK:-${SUITE}_flux2_klein_4b_target3d_imagewam}"
MAX_STEPS="${MAX_STEPS:-10}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"

if [[ ! -v REQUIRE_PSEUDO_DEPTH ]]; then
  case "${TASK}" in
    *_no_pseudo_*) REQUIRE_PSEUDO_DEPTH=false ;;
    *) REQUIRE_PSEUDO_DEPTH=true ;;
  esac
fi
export REQUIRE_PSEUDO_DEPTH

if [ "${SUITE}" = "libero" ]; then
  LIBERO_SPATIAL_DIR="${LIBERO_SPATIAL_DIR:-${DATA_ROOT}/libero_spatial_no_noops_lerobot}"
  LIBERO_OBJECT_DIR="${LIBERO_OBJECT_DIR:-${DATA_ROOT}/libero_object_no_noops_lerobot}"
  LIBERO_GOAL_DIR="${LIBERO_GOAL_DIR:-${DATA_ROOT}/libero_goal_no_noops_lerobot}"
  LIBERO_10_DIR="${LIBERO_10_DIR:-${DATA_ROOT}/libero_10_no_noops_lerobot}"
else
  ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin2.0}"
  NONIDLE_FILTER_PATH="${NONIDLE_FILTER_PATH:-${ROBOTWIN_ROOT}/nonidle_ranges.json}"
fi
if [[ ! -v PRETRAINED_NORM_STATS ]]; then
  if [ "${SUITE}" = "libero" ]; then
    DEFAULT_NORM_STATS="${OUTPUT_ROOT}/target3d/libero/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json"
  else
    DEFAULT_NORM_STATS="${ROBOTWIN_ROOT}/dataset_stats.json"
  fi
  if [ -f "${DEFAULT_NORM_STATS}" ]; then
    PRETRAINED_NORM_STATS="${DEFAULT_NORM_STATS}"
  else
    PRETRAINED_NORM_STATS=none
    echo "[target3d:warning] Default dataset stats not found; stats will be computed: ${DEFAULT_NORM_STATS}" >&2
  fi
fi
export OUTPUT_ROOT LIBERO_SPATIAL_DIR LIBERO_OBJECT_DIR LIBERO_GOAL_DIR LIBERO_10_DIR
export ROBOTWIN_ROOT NONIDLE_FILTER_PATH PRETRAINED_NORM_STATS

target3d_suite_paths_preflight "${SUITE}"
target3d_preflight "${SUITE}" "${GPU_COUNT}"
target3d_train \
  "${SUITE}" "${TASK}" "${GPU_COUNT}" "${RUN_ID}" "${SEED:-42}" "${MAX_STEPS}" \
  "batch_size=${BATCH_SIZE:-1}" \
  "num_workers=${NUM_WORKERS:-2}" \
  "prefetch_factor=${PREFETCH_FACTOR:-1}" \
  "persistent_workers=false" \
  "log_every=1" \
  "save_every=${MAX_STEPS}" \
  "eval_every=${MAX_STEPS}" \
  "wandb.enabled=${WANDB_ENABLED:-false}" \
  "tensorboard.enabled=${TENSORBOARD_ENABLED:-false}" \
  "$@"
