#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SUITE="${SUITE:-libero}"
export GPU_COUNT=1
export MAX_STEPS="${MAX_STEPS:-1000}"
export RUN_ID="${RUN_ID:-warmup-${SUITE}-seed${SEED:-42}}"
export BATCH_SIZE="${BATCH_SIZE:-2}"
exec bash "${SCRIPT_DIR}/run_target3d_smoke.sh" "$@"
