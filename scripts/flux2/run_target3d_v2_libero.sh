#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINE_ROOT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/matched-base-libero-seed42"

export RUN_ID="${RUN_ID:-target3d-v2-libero-seed42}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v2_imagewam}"
export RESUME="${RESUME:-${BASELINE_ROOT}/checkpoints/weights/step_004000.pt}"
export MAX_STEPS="${MAX_STEPS:-8000}"
export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"
export MIN_OUTPUT_FREE_GB="${MIN_OUTPUT_FREE_GB:-250}"

case "${RESUME}" in
  *target3d-proof*|*j1-libero-v23-seed42-r4*)
    printf 'ERROR: Target3D-v2 must branch from the matched baseline, not %s\n' \
      "${RESUME}" >&2
    exit 2
    ;;
esac

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" \
  "warmup_steps=${WARMUP_STEPS:-500}" \
  "$@"
