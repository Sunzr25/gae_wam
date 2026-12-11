#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v51-residual-joint-twin500-libero-seed${SEED:-42}-r1}"
export MAX_STEPS="${MAX_STEPS:-500}"
export SAVE_EVERY="${SAVE_EVERY:-500}"

exec bash "${SCRIPT_DIR}/run_target3d_v51_residual_libero.sh" "$@"
