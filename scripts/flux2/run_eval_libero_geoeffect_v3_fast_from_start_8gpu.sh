#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SCOPE="${1:-standard}"
NUM_GPUS="${NUM_GPUS:-8}"
RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"
METHOD_RUN_ID="libero-geoeffect-v3-fast-from-start-e10-lw0p02-seed42-r1"
METHOD_ROOT="${RUNS_ROOT}/${METHOD_RUN_ID}"
METHOD_CKPT="${METHOD_ROOT}/checkpoints/weights/step_034720.pt"
METHOD_STATS="${METHOD_ROOT}/dataset_stats.json"

BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}"
BASE_CKPT="${BASE_ROOT}/checkpoints/weights/step_034720.pt"
BASE_STATS="${BASE_ROOT}/dataset_stats.json"

fail() { echo "[fast-v3-eval:error] $*" >&2; exit 2; }
case "${SCOPE}" in
  standard|plus|both|preflight) ;;
  *) fail "usage: $0 [standard|plus|both|preflight]" ;;
esac

for path in "${METHOD_CKPT}" "${METHOD_STATS}" "${BASE_CKPT}" "${BASE_STATS}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done

run_standard() {
  local action="${1:-method}"
  NUM_GPUS="${NUM_GPUS}" \
  EVAL_ACTION="${action}" \
  PAIR_ID="libero-geoeffect-v3-fast-from-start-e10-seed42-full40-t0-24-r1" \
  EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_imagewam_paper_repro_full40" \
  BASE_ID="libero-imagewam-paper-repro-e10-seed42-full40-t0-24-r1-imagewam-paper-repro" \
  BASE_CKPT="${BASE_CKPT}" \
  BASE_STATS="${BASE_STATS}" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" \
  METHOD_CKPT="${METHOD_CKPT}" \
  METHOD_STATS="${METHOD_STATS}" \
  METHOD_ID="libero-geoeffect-v3-fast-from-start-e10-seed42-full40-t0-24-r1-geoeffect-v3-fast" \
  REPORT_ROOT="${METHOD_ROOT}/evaluation/full40_t0_24" \
    bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"
}

run_plus() {
  local action="${1:-method}"
  NUM_GPUS="${NUM_GPUS}" \
  EVAL_ACTION="${action}" \
  PAIR_ID="libero-plus-geoeffect-v3-fast-from-start-e10-seed42-full10030-r1" \
  EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_imagewam_paper_repro_full10030" \
  BASE_ID="libero-plus-imagewam-paper-repro-e10-seed42-full10030-r1-imagewam-paper-repro" \
  BASE_CKPT="${BASE_CKPT}" \
  BASE_STATS="${BASE_STATS}" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" \
  METHOD_CKPT="${METHOD_CKPT}" \
  METHOD_STATS="${METHOD_STATS}" \
  METHOD_ID="libero-plus-geoeffect-v3-fast-from-start-e10-seed42-full10030-r1-geoeffect-v3-fast" \
  REPORT_ROOT="${METHOD_ROOT}/evaluation/libero_plus_full10030" \
    bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"
}

case "${SCOPE}" in
  standard)
    run_standard method
    ;;
  plus)
    run_plus method
    run_plus compare
    ;;
  both)
    run_standard method
    run_plus method
    run_plus compare
    ;;
  preflight)
    PREFLIGHT_ONLY=true run_standard both
    PREFLIGHT_ONLY=true run_plus both
    ;;
esac

