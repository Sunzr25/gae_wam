#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"
target3d_init "${SCRIPT_DIR}/../.."

OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
LIBERO_SPATIAL_DIR="${LIBERO_SPATIAL_DIR:-${DATA_ROOT}/libero_spatial_no_noops_lerobot}"
LIBERO_OBJECT_DIR="${LIBERO_OBJECT_DIR:-${DATA_ROOT}/libero_object_no_noops_lerobot}"
LIBERO_GOAL_DIR="${LIBERO_GOAL_DIR:-${DATA_ROOT}/libero_goal_no_noops_lerobot}"
LIBERO_10_DIR="${LIBERO_10_DIR:-${DATA_ROOT}/libero_10_no_noops_lerobot}"
QWEN_CACHE_MIN_FILES="${QWEN_CACHE_MIN_FILES:-40}"
export OUTPUT_ROOT LIBERO_SPATIAL_DIR LIBERO_OBJECT_DIR LIBERO_GOAL_DIR LIBERO_10_DIR
export QWEN_CACHE_MIN_FILES


if [[ -v REQUIRE_PSEUDO_DEPTH ]] &&
   ! target3d_is_true "${REQUIRE_PSEUDO_DEPTH}"; then
  target3d_die "J3 contains full target3d runs; REQUIRE_PSEUDO_DEPTH=false is only valid for a standalone no-pseudo task."
fi
REQUIRE_PSEUDO_DEPTH=true
export REQUIRE_PSEUDO_DEPTH

J3_RUN_ID="${J3_RUN_ID:-j3-$(date -u +%Y%m%d-%H%M%S)}"
J3_STEPS="${J3_STEPS:-5000}"
J3_BASE_SEED="${J3_BASE_SEED:-42}"
J3_MASTER_PORT_BASE="${J3_MASTER_PORT_BASE:-29600}"
IFS=',' read -r -a J3_GPU_IDS <<<"${J3_GPU_IDS:-0,1,2,3,4,5,6,7}"
if [ "${#J3_GPU_IDS[@]}" -ne 8 ]; then
  target3d_die "J3_GPU_IDS must contain exactly eight comma-separated GPU IDs."
fi

TASKS=(
  libero_flux2_klein_4b_target2d_imagewam
  libero_flux2_klein_4b_coarse_3d_imagewam
  libero_flux2_klein_4b_current_only_3d_imagewam
  libero_flux2_klein_4b_target3d_imagewam
  libero_flux2_klein_4b_target3d_no_pseudo_imagewam
  libero_flux2_klein_4b_target3d_no_mask_projection_imagewam
  libero_flux2_klein_4b_target3d_no_initial_mask_imagewam
  libero_flux2_klein_4b_target3d_efficient_imagewam
)
NAMES=(
  target2d
  coarse3d
  current_only3d
  full3d
  full3d_no_pseudo
  full3d_no_mask_projection
  full3d_no_initial_mask
  full3d_efficient_strict
)

target3d_suite_paths_preflight libero
target3d_preflight libero 8

launch_one() {
  local index="$1"
  shift
  local run_id="${J3_RUN_ID}-${NAMES[index]}-seed$((J3_BASE_SEED + index))"
  CUDA_VISIBLE_DEVICES="${J3_GPU_IDS[index]}" \
  MASTER_PORT="$((J3_MASTER_PORT_BASE + index))" \
    target3d_train \
      libero \
      "${TASKS[index]}" \
      1 \
      "${run_id}" \
      "$((J3_BASE_SEED + index))" \
      "${J3_STEPS}" \
      "batch_size=${J3_BATCH_SIZE:-2}" \
      "num_workers=${J3_NUM_WORKERS:-4}" \
      "save_every=${J3_SAVE_EVERY:-1000}" \
      "eval_every=${J3_EVAL_EVERY:-500}" \
      "keep_latest_state_only=true" \
      "$@"
}

if ! target3d_is_true "${TARGET3D_EXECUTE:-false}" ||
   target3d_is_true "${PREFLIGHT_ONLY:-false}"; then
  for index in "${!TASKS[@]}"; do
    launch_one "${index}" "$@"
  done
  exit 0
fi

declare -a pids=()
declare -a run_logs=()
for index in "${!TASKS[@]}"; do
  run_id="${J3_RUN_ID}-${NAMES[index]}-seed$((J3_BASE_SEED + index))"
  run_dir="${OUTPUT_ROOT}/target3d/libero/${run_id}"
  mkdir -p "${run_dir}"
  run_logs[index]="${run_dir}/launcher.log"
  echo "[target3d:j3] gpu=${J3_GPU_IDS[index]} run=${run_id} log=${run_logs[index]}"
  (launch_one "${index}" "$@") >"${run_logs[index]}" 2>&1 &
  pids[index]=$!
done

failures=0
for index in "${!pids[@]}"; do
  if wait "${pids[index]}"; then
    echo "[target3d:j3] completed ${NAMES[index]}"
  else
    echo "[target3d:j3] failed ${NAMES[index]}; see ${run_logs[index]}" >&2
    failures=$((failures + 1))
  fi
done
if [ "${failures}" -ne 0 ]; then
  echo "[target3d:j3] ${failures} run(s) failed. No run was automatically retried." >&2
  exit 1
fi
