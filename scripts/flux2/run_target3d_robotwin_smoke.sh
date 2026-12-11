#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v3-robotwin-smoke-seed${SEED:-42}}"
export MAX_STEPS="${MAX_STEPS:-100}"
export SAVE_EVERY="${SAVE_EVERY:-100}"
export EVAL_EVERY=0
export WANDB_ENABLED=false
export TENSORBOARD_ENABLED=false

exec bash "${SCRIPT_DIR}/run_target3d_j2_robotwin.sh" "$@"
