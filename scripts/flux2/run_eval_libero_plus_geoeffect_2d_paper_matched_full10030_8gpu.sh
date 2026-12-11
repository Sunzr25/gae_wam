#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_plus_geoeffect_paper_matched_full10030}"
PROTOCOL_ROOT="${PROTOCOL_ROOT:-${REPO_ROOT}/artifacts/libero_plus/protocol/full10030_v1}"
TASK_FILE="${TASK_FILE:-${PROTOCOL_ROOT}/tasks.list}"
CLASSIFICATION_FILE="${CLASSIFICATION_FILE:-${REPO_ROOT}/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json}"

PAIR_ID="${PAIR_ID:-libero-plus-geoeffect-2d-paper-e10-seed42-full10030-r1}"
METHOD_RUN_ID="${METHOD_RUN_ID:-libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2}"
METHOD_ROOT="${METHOD_ROOT:-${RUNS_ROOT}/${METHOD_RUN_ID}}"
METHOD_CKPT="${METHOD_CKPT:-${METHOD_ROOT}/checkpoints/weights/step_034720.pt}"
METHOD_STATS="${METHOD_STATS:-${METHOD_ROOT}/dataset_stats.json}"
REPORT_ROOT="${REPORT_ROOT:-${METHOD_ROOT}/evaluation/libero_plus_full10030_2d}"

REFERENCE_PAIR_ID="${REFERENCE_PAIR_ID:-libero-plus-geoeffect-paper-e10-seed42-full10030-r1}"
LAUNCH_ROOT="${EVAL_ROOT}/_launch"
TWO_D_POINTER="${LAUNCH_ROOT}/${PAIR_ID}-geoeffect/resolved_result_dir.txt"
IMAGEWAM_POINTER="${LAUNCH_ROOT}/${REFERENCE_PAIR_ID}-imagewam-release/resolved_result_dir.txt"
TWO_D3D_POINTER="${LAUNCH_ROOT}/${REFERENCE_PAIR_ID}-geoeffect/resolved_result_dir.txt"

fail() { echo "[libero-plus-2d:error] $*" >&2; exit 2; }

result_from_pointer() {
  local pointer="$1"
  [[ -s "${pointer}" ]] || fail "missing result pointer: ${pointer}"
  local result
  result="$(head -n 1 "${pointer}")"
  [[ -s "${result}/summary.json" ]] || fail "incomplete result from ${pointer}: ${result}"
  printf '%s\n' "${result}"
}

echo "[libero-plus-2d] pair_id=${PAIR_ID} checkpoint=${METHOD_CKPT}"
PAIR_ID="${PAIR_ID}" EVAL_ACTION=method EVAL_ROOT="${EVAL_ROOT}" \
METHOD_RUN_ID="${METHOD_RUN_ID}" METHOD_ROOT="${METHOD_ROOT}" \
METHOD_CKPT="${METHOD_CKPT}" METHOD_STATS="${METHOD_STATS}" \
REPORT_ROOT="${REPORT_ROOT}" NUM_GPUS="${NUM_GPUS:-8}" \
  bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"

if [[ "${PREFLIGHT_ONLY:-false}" == true ]]; then
  echo "[libero-plus-2d] preflight complete; comparisons intentionally skipped"
  exit 0
fi

two_d_dir="$(result_from_pointer "${TWO_D_POINTER}")"
imagewam_dir="$(result_from_pointer "${IMAGEWAM_POINTER}")"
two_d3d_dir="$(result_from_pointer "${TWO_D3D_POINTER}")"
mkdir -p "${REPORT_ROOT}"

compare_pair() {
  local baseline_dir="$1" baseline_label="$2" output_stem="$3"
  PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_plus_geoeffect_pair.py" \
      --method-dir "${two_d_dir}" --baseline-dir "${baseline_dir}" \
      --method-label "GeoEffect-2D" --baseline-label "${baseline_label}" \
      --expected-task-file "${TASK_FILE}" \
      --classification-file "${CLASSIFICATION_FILE}" \
      --expected-trials 1 --expected-trial-start 0 \
      --output-json "${REPORT_ROOT}/${output_stem}.json" \
      --output-md "${REPORT_ROOT}/${output_stem}.md"
}

compare_pair "${imagewam_dir}" "ImageWAM" "comparison_vs_imagewam"
compare_pair "${two_d3d_dir}" "GeoEffect-2D+3D" "comparison_vs_geoeffect_2d3d"

echo "[libero-plus-2d] complete report_root=${REPORT_ROOT}"
