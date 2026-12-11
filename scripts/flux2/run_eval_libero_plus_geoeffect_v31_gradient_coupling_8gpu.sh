#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

ACTION="${1:-both}"
NUM_GPUS="${NUM_GPUS:-8}"
RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"

METHOD_RUN_ID="libero-geoeffect-v3-1-gradient-coupling-e10-lw0p02-seed42-r1"
METHOD_ROOT="${RUNS_ROOT}/${METHOD_RUN_ID}"
METHOD_CKPT="${METHOD_ROOT}/checkpoints/weights/step_034720.pt"
METHOD_STATS="${METHOD_ROOT}/dataset_stats.json"

BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}"
BASE_CKPT="${BASE_ROOT}/checkpoints/weights/step_034720.pt"
BASE_STATS="${BASE_ROOT}/dataset_stats.json"

fail() { echo "[v31-libero-plus-eval:error] $*" >&2; exit 2; }
case "${ACTION}" in
  both|method|compare|preflight) ;;
  *) fail "usage: $0 [both|method|compare|preflight]" ;;
esac

for path in "${METHOD_CKPT}" "${METHOD_STATS}" "${BASE_CKPT}" "${BASE_STATS}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done

run_eval() {
  local eval_action="$1"
  NUM_GPUS="${NUM_GPUS}" \
  EVAL_ACTION="${eval_action}" \
  PAIR_ID="libero-plus-geoeffect-v3-1-gradient-coupling-e10-seed42-full10030-r1" \
  EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_imagewam_paper_repro_full10030" \
  BASE_ID="libero-plus-imagewam-paper-repro-e10-seed42-full10030-r1-imagewam-paper-repro" \
  BASE_CKPT="${BASE_CKPT}" \
  BASE_STATS="${BASE_STATS}" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" \
  METHOD_CKPT="${METHOD_CKPT}" \
  METHOD_STATS="${METHOD_STATS}" \
  METHOD_ID="libero-plus-geoeffect-v3-1-gradient-coupling-e10-seed42-full10030-r1-geoeffect-v31" \
  REPORT_ROOT="${METHOD_ROOT}/evaluation/libero_plus_full10030" \
    bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"
}

case "${ACTION}" in
  both)
    run_eval both
    ;;
  method)
    run_eval method
    ;;
  compare)
    run_eval compare
    ;;
  preflight)
    PREFLIGHT_ONLY=true run_eval both
    ;;
esac

