#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


TASK="${TASK:-libero_flux2_klein_4b_target3d_v5_matched_base_imagewam}" \
RUN_ID="${RUN_ID:-target3d-v5-matched-base-libero-formal-s${SEED:-42}-r1}" \
MAX_STEPS="${MAX_STEPS:-30000}" \
RESUME="${RESUME:-null}" \
SAVE_EVERY="${SAVE_EVERY:-2000}" \
EVAL_EVERY="${EVAL_EVERY:-0}" \
WANDB_ENABLED="${WANDB_ENABLED:-false}" \
TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}" \
bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" "$@"
