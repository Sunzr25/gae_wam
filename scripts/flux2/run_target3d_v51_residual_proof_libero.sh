#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_RUN_DIR="${BASE_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
V5_RUN_DIR="${V5_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-joint-libero-formal-s42-r1}"
BASE_CKPT="${BASE_CKPT:-${BASE_RUN_DIR}/checkpoints/weights/step_030000.pt}"
TARGET_COMPONENT_CKPT="${TARGET_COMPONENT_CKPT:-${V5_RUN_DIR}/checkpoints/weights/step_030000.pt}"

for required in "${BASE_CKPT}" "${TARGET_COMPONENT_CKPT}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[v51-proof:error] missing checkpoint: ${required}" >&2
    exit 2
  fi
done

export TASK="${TASK:-libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam}"
export RUN_ID="${RUN_ID:-target3d-v51-residual-proof-libero-seed${SEED:-42}-r1}"
export MAX_STEPS="${MAX_STEPS:-5000}"
export RESUME="${RESUME:-${BASE_CKPT}}"
export SAVE_EVERY="${SAVE_EVERY:-500}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" \
  "target_component_resume=${TARGET_COMPONENT_CKPT}" \
  "$@"
