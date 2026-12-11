#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
RUN_ID="${RUN_ID:-target3d-v55-xyz-adapter-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v55-xyz-adapter-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v55-xyz-eval:error] invalid controlled RUN_ID=${RUN_ID}" >&2
  exit 2
fi
if [[ "$#" -ne 0 ]]; then
  echo "[v55-xyz-eval:error] positional overrides are not accepted." >&2
  exit 2
fi

RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CKPT_PATH="${RUN_DIR}/checkpoints/weights/step_001000.pt"
DATASET_STATS_PATH="${RUN_DIR}/dataset_stats.json"
CHECKPOINT_RUN_CONFIG="${RUN_DIR}/config.yaml"
for required in "${CKPT_PATH}" "${DATASET_STATS_PATH}" "${CHECKPOINT_RUN_CONFIG}"; do
  if [[ ! -s "${required}" ]]; then
    echo "[v55-xyz-eval:error] missing or empty post-training artifact: ${required}" >&2
    exit 2
  fi
done

export RUN_DIR CKPT_PATH DATASET_STATS_PATH CHECKPOINT_RUN_CONFIG
export TASK="libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"
export V51_STAGE=proof
export V51_ACTION=core
export TASK_FILE="${REPO_ROOT}/configs/eval/libero_target3d_smoke_task.list"
export EXPECTED_TASK_COUNT=1
export NUM_TRIALS="${V55_EVAL_NUM_TRIALS:-2}"
export TRIAL_START="${V55_EVAL_TRIAL_START:-13}"
export NUM_GPUS="${V55_EVAL_NUM_GPUS:-8}"
for name in NUM_TRIALS TRIAL_START NUM_GPUS; do
  if [[ ! "${!name}" =~ ^[0-9]+$ ]]; then
    echo "[v55-xyz-eval:error] ${name} must be a non-negative integer: ${!name}" >&2
    exit 2
  fi
done
if (( NUM_TRIALS <= 0 || NUM_GPUS <= 0 || TRIAL_START + NUM_TRIALS > 50 )); then
  echo "[v55-xyz-eval:error] invalid trial/GPU protocol: start=${TRIAL_START} trials=${NUM_TRIALS} gpus=${NUM_GPUS}" >&2
  exit 2
fi
export CHUNK_SIZE=1
export MAX_TASKS_PER_GPU=1
export V51_ID="${RUN_ID}-paired-core-trials${TRIAL_START}-$((TRIAL_START + NUM_TRIALS - 1))"
export EVAL_ROOT="${REPO_ROOT}/evaluate_results/target3d_v55_xyz_adapter_smoke"
export SAVE_ROLLOUT_VIDEO=false
export TARGET3D_EXECUTE=true
export PREFLIGHT_ONLY=false
export DRY_RUN=false

exec bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh"

