#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


export NUM_GPUS="${NUM_GPUS:-8}"
export STEPS="${STEPS:-500}"
export SEED="${SEED:-42}"
export EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
export EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"
export EVAL_SELECTION="geometry_eligible"
export INCLUDE_GEOALIGN="true"
export INCLUDE_FUTURE_MASK="${INCLUDE_FUTURE_MASK:-false}"

exec bash "${SCRIPT_DIR}/run_mask_imagewam_matched_short_pipeline.sh"
