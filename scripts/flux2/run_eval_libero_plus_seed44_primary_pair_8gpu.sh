#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"
BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
METHOD_RUN_ID="libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1"

BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}"
METHOD_ROOT="${RUNS_ROOT}/${METHOD_RUN_ID}"

PAIR_ID="libero-plus-fourway-eval-seed44-full10030-r1"
EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_fourway_eval_seed44_full10030"

env \
  NUM_GPUS=8 \
  EVAL_SEED=44 \
  EVAL_ACTION=both \
  PAIR_ID="${PAIR_ID}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  BASE_ROOT="${BASE_ROOT}" \
  BASE_CKPT="${BASE_ROOT}/checkpoints/weights/step_034720.pt" \
  BASE_STATS="${BASE_ROOT}/dataset_stats.json" \
  BASE_ID="${PAIR_ID}-imagewam" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" \
  METHOD_ROOT="${METHOD_ROOT}" \
  METHOD_CKPT="${METHOD_ROOT}/checkpoints/weights/step_034720.pt" \
  METHOD_STATS="${METHOD_ROOT}/dataset_stats.json" \
  METHOD_ID="${PAIR_ID}-2d3d" \
  REPORT_ROOT="${METHOD_ROOT}/evaluation/libero_plus_full10030_eval_seed44" \
  PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}" \
  bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"

