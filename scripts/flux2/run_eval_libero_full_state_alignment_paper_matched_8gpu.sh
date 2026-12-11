#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
NUM_GPUS=8
EVAL_SEED=42
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"

RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"
BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
METHOD_RUN_ID="libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1"
BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}"
METHOD_ROOT="${METHOD_ROOT:-${RUNS_ROOT}/${METHOD_RUN_ID}}"
BASE_CKPT="${BASE_ROOT}/checkpoints/weights/step_034720.pt"
BASE_STATS="${BASE_ROOT}/dataset_stats.json"
METHOD_STATS="${METHOD_ROOT}/dataset_stats.json"
FINAL_METHOD_CKPT="${METHOD_ROOT}/checkpoints/weights/step_034720.pt"
METHOD_CKPT="${FINAL_METHOD_CKPT}"

STD_BASE_RESULT="${REPO_ROOT}/evaluate_results/libero_imagewam_paper_repro_full40/${BASE_RUN_ID}/libero-imagewam-paper-repro-e10-seed42-full40-t0-24-r1-imagewam-paper-repro"
PLUS_BASE_RESULT="${REPO_ROOT}/evaluate_results/libero_plus_imagewam_paper_repro_full10030/${BASE_RUN_ID}/libero-plus-imagewam-paper-repro-e10-seed42-full10030-r1-imagewam-paper-repro"

STD_PAIR_ID="libero-full-state-align-paper-e10-seed42-full40-t0-24-r1"
STD_EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_full_state_alignment_paper_matched_full40"
STD_REPORT_ROOT="${METHOD_ROOT}/evaluation/full40_t0_24"

PLUS_PAIR_ID="libero-plus-full-state-align-paper-e10-seed42-full10030-r1"
PLUS_EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_full_state_alignment_paper_matched_full10030"
PLUS_REPORT_ROOT="${METHOD_ROOT}/evaluation/libero_plus_full10030"

fail() {
  echo "[full-state-align-eval:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"

if [[ "${PREFLIGHT_ONLY}" == true && ! -s "${METHOD_CKPT}" ]]; then
  METHOD_CKPT="$(find "${METHOD_ROOT}/checkpoints/weights" -maxdepth 1 -type f \
    -name 'step_*.pt' -print 2>/dev/null | sort -V | tail -n 1)"
  [[ -n "${METHOD_CKPT}" && -s "${METHOD_CKPT}" ]] \
    || fail "no checkpoint is available for preflight"
  echo "[full-state-align-eval] preflight uses intermediate checkpoint=${METHOD_CKPT}"
fi

for path in \
  "${BASE_CKPT}" "${BASE_STATS}" "${METHOD_CKPT}" "${METHOD_STATS}" \
  "${STD_BASE_RESULT}/summary.json" "${PLUS_BASE_RESULT}/summary.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done

if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  [[ "${METHOD_CKPT}" == "${FINAL_METHOD_CKPT}" ]] \
    || fail "formal evaluation must use the final checkpoint"
  [[ -s "${METHOD_ROOT}/run_status.txt" ]] \
    || fail "training completion receipt is missing: ${METHOD_ROOT}/run_status.txt"
fi

write_baseline_pointer() {
  local pointer="$1" result="$2"
  mkdir -p "$(dirname "${pointer}")"
  if [[ -s "${pointer}" && "$(head -n 1 "${pointer}")" != "${result}" ]]; then
    fail "baseline pointer already targets a different result: ${pointer}"
  fi
  printf '%s\n' "${result}" >"${pointer}"
}

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  STD_PAIR_ID="${STD_PAIR_ID}-preflight"
  STD_EVAL_ROOT="${STD_EVAL_ROOT}_preflight"
  STD_REPORT_ROOT="${STD_REPORT_ROOT}_preflight"
  PLUS_PAIR_ID="${PLUS_PAIR_ID}-preflight"
  PLUS_EVAL_ROOT="${PLUS_EVAL_ROOT}_preflight"
  PLUS_REPORT_ROOT="${PLUS_REPORT_ROOT}_preflight"
fi

STD_BASE_ID="${STD_PAIR_ID}-imagewam"
STD_METHOD_ID="${STD_PAIR_ID}-full-state-align"
PLUS_BASE_ID="${PLUS_PAIR_ID}-imagewam"
PLUS_METHOD_ID="${PLUS_PAIR_ID}-full-state-align"

write_baseline_pointer \
  "${STD_EVAL_ROOT}/_launch/${STD_BASE_ID}/resolved_result_dir.txt" \
  "${STD_BASE_RESULT}"
write_baseline_pointer \
  "${PLUS_EVAL_ROOT}/_launch/${PLUS_BASE_ID}/resolved_result_dir.txt" \
  "${PLUS_BASE_RESULT}"

echo "[full-state-align-eval] phase=standard-libero checkpoint=${METHOD_CKPT}"
env \
  NUM_GPUS="${NUM_GPUS}" EVAL_SEED="${EVAL_SEED}" EVAL_ACTION=both \
  PAIR_ID="${STD_PAIR_ID}" EVAL_ROOT="${STD_EVAL_ROOT}" \
  BASE_ROOT="${BASE_ROOT}" BASE_CKPT="${BASE_CKPT}" BASE_STATS="${BASE_STATS}" \
  BASE_ID="${STD_BASE_ID}" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" METHOD_ROOT="${METHOD_ROOT}" \
  METHOD_CKPT="${METHOD_CKPT}" METHOD_STATS="${METHOD_STATS}" \
  METHOD_ID="${STD_METHOD_ID}" REPORT_ROOT="${STD_REPORT_ROOT}" \
  PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"

echo "[full-state-align-eval] phase=libero-plus checkpoint=${METHOD_CKPT}"
env \
  NUM_GPUS="${NUM_GPUS}" EVAL_SEED="${EVAL_SEED}" EVAL_ACTION=both \
  PAIR_ID="${PLUS_PAIR_ID}" EVAL_ROOT="${PLUS_EVAL_ROOT}" \
  BASE_ROOT="${BASE_ROOT}" BASE_CKPT="${BASE_CKPT}" BASE_STATS="${BASE_STATS}" \
  BASE_ID="${PLUS_BASE_ID}" \
  METHOD_RUN_ID="${METHOD_RUN_ID}" METHOD_ROOT="${METHOD_ROOT}" \
  METHOD_CKPT="${METHOD_CKPT}" METHOD_STATS="${METHOD_STATS}" \
  METHOD_ID="${PLUS_METHOD_ID}" REPORT_ROOT="${PLUS_REPORT_ROOT}" \
  PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
  bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[full-state-align-eval] preflight complete; no rollout started"
else
  echo "[full-state-align-eval] complete"
  echo "[full-state-align-eval] standard_report=${STD_REPORT_ROOT}/comparison.md"
  echo "[full-state-align-eval] plus_report=${PLUS_REPORT_ROOT}/comparison.md"
fi

