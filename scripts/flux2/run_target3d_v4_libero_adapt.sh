#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v4-adapt-libero-seed${SEED:-42}}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v4_adapt_imagewam}"
export RESUME="${RESUME:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v2-libero-seed42/checkpoints/weights/step_008000.pt}"
export MAX_STEPS="${MAX_STEPS:-4000}"
export SAVE_EVERY="${SAVE_EVERY:-1000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" "$@"
