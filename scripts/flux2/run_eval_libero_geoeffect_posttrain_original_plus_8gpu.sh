#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[geoeffect-posttrain] stage=original-libero-full40 action=both"
NUM_GPUS="${NUM_GPUS:-8}" EVAL_ACTION=both LIBERO_BENCHMARK_PROVIDER=libero \
  PAIR_ID="${ORIGINAL_PAIR_ID:-libero-geoeffect-paper-e10-seed42-full40-t0-24-r2}" \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"

echo "[geoeffect-posttrain] stage=libero-plus-full10030 action=both"
NUM_GPUS="${NUM_GPUS:-8}" EVAL_ACTION=both LIBERO_BENCHMARK_PROVIDER=libero \
  PAIR_ID="${PLUS_PAIR_ID:-libero-plus-geoeffect-paper-e10-seed42-full10030-r1}" \
  bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"

echo "[geoeffect-posttrain] completed original LIBERO and LIBERO-Plus paired evaluations"
