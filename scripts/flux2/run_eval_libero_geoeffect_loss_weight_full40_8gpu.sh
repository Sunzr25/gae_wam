#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_all_40_tasks.list}"
REPORT_ROOT="${REPORT_ROOT:-${REPO_ROOT}/artifacts/geoeffect/libero_loss_weight_full40_selection_v1}"

RUN_001="${RUN_001:-libero-geoeffect-paper-matched-e10-lw0p01-seed42-r1}"
RUN_002="${RUN_002:-libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1}"
RUN_005="${RUN_005:-libero-geoeffect-paper-matched-e10-lw0p05-seed42-r1}"
PAIR_001="${PAIR_001:-libero-geoeffect-lw0p01-e10-seed42-full40-t0-24-r1}"
PAIR_005="${PAIR_005:-libero-geoeffect-lw0p05-e10-seed42-full40-t0-24-r1}"
PAIR_002="${PAIR_002:-libero-geoeffect-paper-e10-seed42-full40-t0-24-r2}"

fail() { echo "[libero-geoeffect-lw-full40:error] $*" >&2; exit 2; }

run_new_arm() {
  local run_id="$1"
  local pair_id="$2"
  local run_root="${RUNS_ROOT}/${run_id}"
  local checkpoint="${run_root}/checkpoints/weights/step_034720.pt"
  local stats="${run_root}/dataset_stats.json"
  [[ -s "${checkpoint}" ]] || fail "missing checkpoint: ${checkpoint}"
  [[ -s "${stats}" ]] || fail "missing dataset stats: ${stats}"

  echo "[libero-geoeffect-lw-full40] evaluating run=${run_id} pair=${pair_id}"
  EVAL_ACTION=method \
  PAIR_ID="${pair_id}" \
  EVAL_ROOT="${EVAL_ROOT}" \
  METHOD_RUN_ID="${run_id}" \
  METHOD_ROOT="${run_root}" \
  METHOD_CKPT="${checkpoint}" \
  METHOD_STATS="${stats}" \
  REPORT_ROOT="${run_root}/evaluation/full40_t0_24" \
  NUM_GPUS=8 \
    bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"
}

read_result_pointer() {
  local pair_id="$1"
  local pointer="${EVAL_ROOT}/_launch/${pair_id}-geoeffect/resolved_result_dir.txt"
  [[ -s "${pointer}" ]] || fail "missing result pointer: ${pointer}"
  local result_dir
  result_dir="$(head -n 1 "${pointer}")"
  [[ -s "${result_dir}/summary.json" ]] || fail "incomplete result: ${result_dir}"
  printf '%s\n' "${result_dir}"
}

mkdir -p "${REPORT_ROOT}"
run_new_arm "${RUN_001}" "${PAIR_001}"
run_new_arm "${RUN_005}" "${PAIR_005}"

RESULT_001="$(read_result_pointer "${PAIR_001}")"
RESULT_002="$(read_result_pointer "${PAIR_002}")"
RESULT_005="$(read_result_pointer "${PAIR_005}")"

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_policy_arms.py" \
  --arm "lw0p01=${RESULT_001}" \
  --arm "lw0p02=${RESULT_002}" \
  --arm "lw0p05=${RESULT_005}" \
  --selection-weight "lw0p01=0.01" \
  --selection-weight "lw0p02=0.02" \
  --selection-weight "lw0p05=0.05" \
  --expected-task-file "${TASK_FILE}" \
  --expected-trials 25 \
  --expected-trial-start 0 \
  --protocol-name "GeoEffect loss-weight selection on standard LIBERO full-40" \
  --output-json "${REPORT_ROOT}/comparison.json" \
  --output-md "${REPORT_ROOT}/comparison.md"

recommended_weight="$(${PYTHON_BIN} - "${REPORT_ROOT}/comparison.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle)["selection"]["recommended_weight"])
PY
)"
printf 'status=completed\nfinished_at=%s\nrecommended_weight=%s\nreport=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  "${recommended_weight}" \
  "${REPORT_ROOT}/comparison.json" \
  > "${REPORT_ROOT}/status.txt"

echo "[libero-geoeffect-lw-full40] complete recommended_weight=${recommended_weight}"
echo "[libero-geoeffect-lw-full40] report=${REPORT_ROOT}/comparison.md"
