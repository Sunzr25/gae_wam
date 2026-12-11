#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

NUM_GPUS="${NUM_GPUS:-8}"
NUM_TRIALS="${NUM_TRIALS:-5}"
TRIAL_START="${TRIAL_START:-13}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-8}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_target3d_reliability_hard_tasks.list}"


REFERENCE_TRIPLET_ID="${REFERENCE_TRIPLET_ID:-target3d-v5-joint-hard-trials13-17-20260806-r1}"
REFERENCE_ROOT="${REFERENCE_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v5_joint_reliability/target3d_libero_target3d-v5-joint-libero-formal-s42-r1}"
OFF_DIR="${OFF_DIR:-${REFERENCE_ROOT}/${REFERENCE_TRIPLET_ID}-off}"
DEFAULT_DIR="${DEFAULT_DIR:-${REFERENCE_ROOT}/${REFERENCE_TRIPLET_ID}-routed-v5}"

SWEEP_ID="${SWEEP_ID:-target3d-v5-threshold-sweep-trials13-17-$(date -u +%Y%m%d_%H%M%S)}"
SWEEP_ROOT="${SWEEP_ROOT:-${REFERENCE_ROOT}}"
AGGRESSIVE_DIR="${AGGRESSIVE_DIR:-${SWEEP_ROOT}/${SWEEP_ID}-aggressive}"
CONSERVATIVE_DIR="${CONSERVATIVE_DIR:-${SWEEP_ROOT}/${SWEEP_ID}-conservative}"
REPORT_JSON="${REPORT_JSON:-${SWEEP_ROOT}/${SWEEP_ID}-comparison.json}"
REPORT_MD="${REPORT_MD:-${SWEEP_ROOT}/${SWEEP_ID}-comparison.md}"
SWEEP_ACTION="${SWEEP_ACTION:-all}"

require_complete_reference() {
  local label="$1"
  local result_dir="$2"
  if [[ ! -s "${result_dir}/summary.json" || ! -s "${result_dir}/model_overrides.yaml" ]]; then
    echo "[error] Missing ${label} reference artifacts: ${result_dir}" >&2
    return 1
  fi
  "${PYTHON_BIN}" - "${label}" "${result_dir}" <<'PY'
import json
import sys
from pathlib import Path

label, root = sys.argv[1], Path(sys.argv[2])
summary = json.loads((root / "summary.json").read_text())
failed = summary.get("failed_tasks", [])
if failed:
    raise SystemExit(f"[error] {label} reference has failed tasks: {failed}")
print(f"[ok] complete reference: {label} -> {root}")
PY
}

run_candidate() {
  local label="$1"
  local low="$2"
  local high="$3"
  local output_dir="$4"
  shift 4

  echo "[sweep] ${label}: low=${low}, high=${high}, output=${output_dir}"
  TRIPLET_ACTION=rg \
  TRIPLET_ID="${SWEEP_ID}-${label}" \
  TRIPLET_ROOT="${SWEEP_ROOT}" \
  RG_OUTPUT_DIR="${output_dir}" \
  RELIABILITY_LOW="${low}" \
  RELIABILITY_HIGH="${high}" \
  RELIABILITY_FLOOR="${RELIABILITY_FLOOR:-0.0}" \
  NUM_GPUS="${NUM_GPUS}" \
  NUM_TRIALS="${NUM_TRIALS}" \
  TRIAL_START="${TRIAL_START}" \
  EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT}" \
  TASK_FILE="${TASK_FILE}" \
  bash "${SCRIPT_DIR}/run_eval_target3d_v5_joint_libero_hard.sh" "$@"
}

compare_sweep() {
  require_complete_reference off "${OFF_DIR}"
  require_complete_reference default "${DEFAULT_DIR}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_target3d_threshold_sweep.py" \
    --off-dir "${OFF_DIR}" \
    --candidate "aggressive:0.20:0.55:${AGGRESSIVE_DIR}" \
    --candidate "default:0.25:0.60:${DEFAULT_DIR}" \
    --candidate "conservative:0.30:0.65:${CONSERVATIVE_DIR}" \
    --default-label default \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials "${NUM_TRIALS}" \
    --expected-trial-start "${TRIAL_START}" \
    --output-json "${REPORT_JSON}" \
    --output-md "${REPORT_MD}"
  echo "[done] ${REPORT_MD}"
}

case "${SWEEP_ACTION}" in
  aggressive)
    run_candidate aggressive 0.20 0.55 "${AGGRESSIVE_DIR}" "$@"
    ;;
  conservative)
    run_candidate conservative 0.30 0.65 "${CONSERVATIVE_DIR}" "$@"
    ;;
  compare)
    compare_sweep
    ;;
  all)
    require_complete_reference off "${OFF_DIR}"
    require_complete_reference default "${DEFAULT_DIR}"
    run_candidate aggressive 0.20 0.55 "${AGGRESSIVE_DIR}" "$@"
    run_candidate conservative 0.30 0.65 "${CONSERVATIVE_DIR}" "$@"
    if [[ "${TARGET3D_EXECUTE:-true}" == "true" && "${PREFLIGHT_ONLY:-false}" != "true" ]]; then
      compare_sweep
    else
      echo "[preflight] Evaluation was not executed; comparison skipped."
    fi
    ;;
  *)
    echo "[error] SWEEP_ACTION must be all, aggressive, conservative, or compare; got ${SWEEP_ACTION}" >&2
    exit 2
    ;;
esac
