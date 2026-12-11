#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_ROOT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/matched-base-libero-seed42"

export RUN_ID="${RUN_ID:-target3d-proof-libero-seed42}"
export RESUME="${RESUME:-${BASELINE_ROOT}/checkpoints/weights/step_004000.pt}"
export MAX_STEPS="${MAX_STEPS:-26000}"
export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" \
  "task=libero_flux2_klein_4b_target3d_proof_imagewam" \
  "warmup_steps=${WARMUP_STEPS:-500}" \
  "$@"
