#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUN_ROOT="${RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/libero-imagewam-paper-repro-e10-seed42-r1}"
PAIR_ID="${PAIR_ID:-libero-imagewam-paper-repro-e10-seed42-full40-t0-24-r1}"

PAIR_ID="${PAIR_ID}" \
EVAL_ACTION=baseline \
BASE_ID="${PAIR_ID}-imagewam-paper-repro" \
BASE_CKPT="${RUN_ROOT}/checkpoints/weights/step_034720.pt" \
BASE_STATS="${RUN_ROOT}/dataset_stats.json" \
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_imagewam_paper_repro_full40}" \
NUM_GPUS="${NUM_GPUS:-8}" \
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}" \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"
