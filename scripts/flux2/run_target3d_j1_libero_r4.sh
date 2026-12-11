#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-j1-libero-v23-seed42-r4}"
export RESUME="${RESUME:-null}"
export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"

case "${RESUME}" in
  null|none|None|"")
    ;;
  *j1-libero-v23-seed42-r4*)
    ;;
  *)
    printf 'ERROR: r4 cannot resume a pre-r4 geometry checkpoint: %s\n' \
      "${RESUME}" >&2
    exit 2
    ;;
esac

exec bash "${SCRIPT_DIR}/run_target3d_j1_libero_v23.sh" "$@"
