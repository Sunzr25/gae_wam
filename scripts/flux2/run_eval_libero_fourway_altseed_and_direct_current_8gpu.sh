#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
CURRENT_EVAL_SEED=42
ALT_EVAL_SEED="${ALT_EVAL_SEED:-43}"

RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"
BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
DIRECT_RUN_ID="libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1"
ONLY2D_RUN_ID="libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2"
GEO3D_RUN_ID="libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1"

BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}"
DIRECT_ROOT="${RUNS_ROOT}/${DIRECT_RUN_ID}"
ONLY2D_ROOT="${RUNS_ROOT}/${ONLY2D_RUN_ID}"
GEO3D_ROOT="${RUNS_ROOT}/${GEO3D_RUN_ID}"
BASE_CKPT="${BASE_ROOT}/checkpoints/weights/step_034720.pt"
DIRECT_CKPT="${DIRECT_ROOT}/checkpoints/weights/step_034720.pt"
ONLY2D_CKPT="${ONLY2D_ROOT}/checkpoints/weights/step_034720.pt"
GEO3D_CKPT="${GEO3D_ROOT}/checkpoints/weights/step_034720.pt"
BASE_STATS="${BASE_ROOT}/dataset_stats.json"
DIRECT_STATS="${DIRECT_ROOT}/dataset_stats.json"
ONLY2D_STATS="${ONLY2D_ROOT}/dataset_stats.json"
GEO3D_STATS="${GEO3D_ROOT}/dataset_stats.json"


if [[ "${ALT_EVAL_SEED}" -eq 44 ]]; then
  METHOD_SPECS=(
    "2d3d|${GEO3D_RUN_ID}|${GEO3D_ROOT}|${GEO3D_CKPT}|${GEO3D_STATS}"
    "directalign|${DIRECT_RUN_ID}|${DIRECT_ROOT}|${DIRECT_CKPT}|${DIRECT_STATS}"
    "only2d|${ONLY2D_RUN_ID}|${ONLY2D_ROOT}|${ONLY2D_CKPT}|${ONLY2D_STATS}"
  )
else
  METHOD_SPECS=(
    "directalign|${DIRECT_RUN_ID}|${DIRECT_ROOT}|${DIRECT_CKPT}|${DIRECT_STATS}"
    "only2d|${ONLY2D_RUN_ID}|${ONLY2D_ROOT}|${ONLY2D_CKPT}|${ONLY2D_STATS}"
    "2d3d|${GEO3D_RUN_ID}|${GEO3D_ROOT}|${GEO3D_CKPT}|${GEO3D_STATS}"
  )
fi

TASK40="${REPO_ROOT}/configs/eval/libero_all_40_tasks.list"
PLUS_PROTOCOL_ROOT="${REPO_ROOT}/artifacts/libero_plus/protocol/full10030_v1"
TASK10030="${PLUS_PROTOCOL_ROOT}/tasks.list"
PLUS_CLASSIFICATION="${REPO_ROOT}/third_party/LIBERO-plus/libero/libero/benchmark/task_classification.json"

CURRENT_STD_BASE="${REPO_ROOT}/evaluate_results/libero_imagewam_paper_repro_full40/${BASE_RUN_ID}/libero-imagewam-paper-repro-e10-seed42-full40-t0-24-r1-imagewam-paper-repro"
CURRENT_STD_DIRECT="${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40/${DIRECT_RUN_ID}/libero-geoeffect-direct-paper-e10-seed42-full40-t0-24-r1-geoeffect"
CURRENT_STD_ONLY2D="${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40/${ONLY2D_RUN_ID}/libero-geoeffect-2d-paper-e10-seed42-full40-t0-24-r1-geoeffect"
CURRENT_STD_GEO3D="${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40/${GEO3D_RUN_ID}/libero-geoeffect-paper-e10-seed42-full40-t0-24-r2-geoeffect"
CURRENT_PLUS_BASE="${REPO_ROOT}/evaluate_results/libero_plus_imagewam_paper_repro_full10030/${BASE_RUN_ID}/libero-plus-imagewam-paper-repro-e10-seed42-full10030-r1-imagewam-paper-repro"

CURRENT_STD_REPORT="${REPO_ROOT}/artifacts/reports/libero_fourway_eval_seed42_paper_matched"
CURRENT_PLUS_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_fourway_eval_seed42_full10030"
CURRENT_PLUS_PAIR="libero-plus-fourway-eval-seed42-full10030-r1"
CURRENT_PLUS_BASE_ID="${CURRENT_PLUS_PAIR}-imagewam-paper-repro"
CURRENT_PLUS_DIRECT_ID="${CURRENT_PLUS_PAIR}-directalign"
CURRENT_PLUS_DIRECT_REPORT="${DIRECT_ROOT}/evaluation/libero_plus_full10030_eval_seed42_paper_baseline"

ALT_STD_ROOT="${REPO_ROOT}/evaluate_results/libero_fourway_eval_seed${ALT_EVAL_SEED}_full40"
ALT_STD_PAIR="libero-fourway-eval-seed${ALT_EVAL_SEED}-full40-t0-24-r1"
ALT_STD_BASE_ID="${ALT_STD_PAIR}-imagewam"
ALT_STD_REPORT="${REPO_ROOT}/artifacts/reports/libero_fourway_eval_seed${ALT_EVAL_SEED}_paper_matched"

ALT_PLUS_ROOT="${REPO_ROOT}/evaluate_results/libero_plus_fourway_eval_seed${ALT_EVAL_SEED}_full10030"
ALT_PLUS_PAIR="libero-plus-fourway-eval-seed${ALT_EVAL_SEED}-full10030-r1"
ALT_PLUS_BASE_ID="${ALT_PLUS_PAIR}-imagewam"

fail() {
  echo "[libero-fourway-altseed:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this registered evaluation requires NUM_GPUS=8"
[[ "${ALT_EVAL_SEED}" =~ ^[0-9]+$ ]] || fail "ALT_EVAL_SEED must be a non-negative integer"
[[ "${ALT_EVAL_SEED}" -ne "${CURRENT_EVAL_SEED}" ]] || fail "alternate eval seed must differ from 42"
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"

for path in \
  "${BASE_CKPT}" "${DIRECT_CKPT}" "${ONLY2D_CKPT}" "${GEO3D_CKPT}" \
  "${BASE_STATS}" "${DIRECT_STATS}" "${ONLY2D_STATS}" "${GEO3D_STATS}" \
  "${TASK40}" "${PLUS_CLASSIFICATION}" \
  "${CURRENT_STD_BASE}/summary.json" "${CURRENT_STD_DIRECT}/summary.json" \
  "${CURRENT_STD_ONLY2D}/summary.json" "${CURRENT_STD_GEO3D}/summary.json" \
  "${CURRENT_PLUS_BASE}/summary.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done

"${PYTHON_BIN}" - \
  "${CURRENT_STD_BASE}" "${CURRENT_STD_DIRECT}" "${CURRENT_STD_ONLY2D}" \
  "${CURRENT_STD_GEO3D}" "${CURRENT_PLUS_BASE}" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "/data/user/mask3dimagewam/maskimagewam/scripts/analysis")
from compare_target3d_paired_eval import _load_results

roots = [Path(raw).resolve() for raw in sys.argv[1:]]
for root in roots:
    summary = json.loads((root / "summary.json").read_text())
    results = summary["task_results"]
    expected = 10_030 if "libero_plus" in str(root) else 40
    assert len(results) == expected, (root, len(results), expected)
    rows = _load_results(root).values()
    seeds = {row.get("evaluation_seed") for row in rows}
    assert seeds == {42}, (root, seeds)
    assert not (root / "failed_tasks.txt").is_file() or not (root / "failed_tasks.txt").read_text().strip()
print("[libero-fourway-altseed] retained seed-42 result audit: PASS")
PY

if [[ ! -s "${TASK10030}" ]]; then
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/prepare_libero_plus_manifest.py" \
    --libero-plus-root "${REPO_ROOT}/third_party/LIBERO-plus" \
    --task-file "${TASK10030}" \
    --protocol-json "${PLUS_PROTOCOL_ROOT}/protocol.json" >/dev/null
fi
[[ "$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK10030}")" -eq 10030 ]] \
  || fail "LIBERO-Plus manifest does not contain 10,030 tasks"

common_standard_env() {
  env \
    NUM_GPUS="${NUM_GPUS}" PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
    EVAL_SEED="${ALT_EVAL_SEED}" PAIR_ID="${ALT_STD_PAIR}" \
    EVAL_ROOT="${ALT_STD_ROOT}" BASE_ROOT="${BASE_ROOT}" \
    BASE_CKPT="${BASE_CKPT}" BASE_STATS="${BASE_STATS}" \
    BASE_ID="${ALT_STD_BASE_ID}" \
    "$@" \
    bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"
}

common_plus_env() {
  local eval_seed="$1" pair_id="$2" eval_root="$3" base_id="$4"
  shift 4
  env \
    NUM_GPUS="${NUM_GPUS}" PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
    EVAL_SEED="${eval_seed}" PAIR_ID="${pair_id}" EVAL_ROOT="${eval_root}" \
    BASE_ROOT="${BASE_ROOT}" BASE_CKPT="${BASE_CKPT}" BASE_STATS="${BASE_STATS}" \
    BASE_ID="${base_id}" \
    "$@" \
    bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"
}

echo "[libero-fourway-altseed] phase=seed42_standard_direct offline pairing"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  mkdir -p "${CURRENT_STD_REPORT}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_policy_arms.py" \
    --arm "imagewam=${CURRENT_STD_BASE}" \
    --arm "directalign=${CURRENT_STD_DIRECT}" \
    --arm "only2d=${CURRENT_STD_ONLY2D}" \
    --arm "2d3d=${CURRENT_STD_GEO3D}" \
    --expected-task-file "${TASK40}" --expected-trials 25 --expected-trial-start 0 \
    --protocol-name "Paper-matched LIBERO four-way comparison, evaluation seed 42" \
    --output-json "${CURRENT_STD_REPORT}/comparison.json" \
    --output-md "${CURRENT_STD_REPORT}/comparison.md"
fi

echo "[libero-fourway-altseed] phase=seed42_plus_direct"
CURRENT_PLUS_BASE_POINTER="${CURRENT_PLUS_ROOT}/_launch/${CURRENT_PLUS_BASE_ID}/resolved_result_dir.txt"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  mkdir -p "$(dirname "${CURRENT_PLUS_BASE_POINTER}")"
  if [[ -s "${CURRENT_PLUS_BASE_POINTER}" ]] && \
     [[ "$(head -n 1 "${CURRENT_PLUS_BASE_POINTER}")" != "${CURRENT_PLUS_BASE}" ]]; then
    fail "seed-42 Plus baseline pointer binds a different result"
  fi
  printf '%s\n' "${CURRENT_PLUS_BASE}" >"${CURRENT_PLUS_BASE_POINTER}"
fi
common_plus_env \
  42 "${CURRENT_PLUS_PAIR}" "${CURRENT_PLUS_ROOT}" "${CURRENT_PLUS_BASE_ID}" \
  EVAL_ACTION=method METHOD_RUN_ID="${DIRECT_RUN_ID}" METHOD_ROOT="${DIRECT_ROOT}" \
  METHOD_CKPT="${DIRECT_CKPT}" METHOD_STATS="${DIRECT_STATS}" \
  METHOD_ID="${CURRENT_PLUS_DIRECT_ID}" REPORT_ROOT="${CURRENT_PLUS_DIRECT_REPORT}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  common_plus_env \
    42 "${CURRENT_PLUS_PAIR}" "${CURRENT_PLUS_ROOT}" "${CURRENT_PLUS_BASE_ID}" \
    EVAL_ACTION=compare METHOD_RUN_ID="${DIRECT_RUN_ID}" METHOD_ROOT="${DIRECT_ROOT}" \
    METHOD_CKPT="${DIRECT_CKPT}" METHOD_STATS="${DIRECT_STATS}" \
    METHOD_ID="${CURRENT_PLUS_DIRECT_ID}" REPORT_ROOT="${CURRENT_PLUS_DIRECT_REPORT}"
fi

echo "[libero-fourway-altseed] phase=seed${ALT_EVAL_SEED}_standard_fourway"
common_standard_env EVAL_ACTION=baseline
for spec in "${METHOD_SPECS[@]}"; do
  IFS='|' read -r label run_id root ckpt stats <<<"${spec}"
  common_standard_env \
    EVAL_ACTION=method METHOD_RUN_ID="${run_id}" METHOD_ROOT="${root}" \
    METHOD_CKPT="${ckpt}" METHOD_STATS="${stats}" \
    METHOD_ID="${ALT_STD_PAIR}-${label}" \
    REPORT_ROOT="${root}/evaluation/full40_eval_seed${ALT_EVAL_SEED}"
done

if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  ALT_STD_BASE_POINTER="${ALT_STD_ROOT}/_launch/${ALT_STD_BASE_ID}/resolved_result_dir.txt"
  mkdir -p "${ALT_STD_REPORT}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_policy_arms.py" \
    --arm "imagewam=$(head -n 1 "${ALT_STD_BASE_POINTER}")" \
    --arm "directalign=$(head -n 1 "${ALT_STD_ROOT}/_launch/${ALT_STD_PAIR}-directalign/resolved_result_dir.txt")" \
    --arm "only2d=$(head -n 1 "${ALT_STD_ROOT}/_launch/${ALT_STD_PAIR}-only2d/resolved_result_dir.txt")" \
    --arm "2d3d=$(head -n 1 "${ALT_STD_ROOT}/_launch/${ALT_STD_PAIR}-2d3d/resolved_result_dir.txt")" \
    --expected-task-file "${TASK40}" --expected-trials 25 --expected-trial-start 0 \
    --protocol-name "Paper-matched LIBERO four-way comparison, evaluation seed ${ALT_EVAL_SEED}" \
    --output-json "${ALT_STD_REPORT}/comparison.json" \
    --output-md "${ALT_STD_REPORT}/comparison.md"
fi

echo "[libero-fourway-altseed] phase=seed${ALT_EVAL_SEED}_plus_fourway"
common_plus_env \
  "${ALT_EVAL_SEED}" "${ALT_PLUS_PAIR}" "${ALT_PLUS_ROOT}" "${ALT_PLUS_BASE_ID}" \
  EVAL_ACTION=baseline
for spec in "${METHOD_SPECS[@]}"; do
  IFS='|' read -r label run_id root ckpt stats <<<"${spec}"
  report_root="${root}/evaluation/libero_plus_full10030_eval_seed${ALT_EVAL_SEED}"
  common_plus_env \
    "${ALT_EVAL_SEED}" "${ALT_PLUS_PAIR}" "${ALT_PLUS_ROOT}" "${ALT_PLUS_BASE_ID}" \
    EVAL_ACTION=method METHOD_RUN_ID="${run_id}" METHOD_ROOT="${root}" \
    METHOD_CKPT="${ckpt}" METHOD_STATS="${stats}" \
    METHOD_ID="${ALT_PLUS_PAIR}-${label}" REPORT_ROOT="${report_root}"
  if [[ "${PREFLIGHT_ONLY}" != true ]]; then
    common_plus_env \
      "${ALT_EVAL_SEED}" "${ALT_PLUS_PAIR}" "${ALT_PLUS_ROOT}" "${ALT_PLUS_BASE_ID}" \
      EVAL_ACTION=compare METHOD_RUN_ID="${run_id}" METHOD_ROOT="${root}" \
      METHOD_CKPT="${ckpt}" METHOD_STATS="${stats}" \
      METHOD_ID="${ALT_PLUS_PAIR}-${label}" REPORT_ROOT="${report_root}"
  fi
done

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-fourway-altseed] preflight complete; no rollout started"
else
  echo "[libero-fourway-altseed] complete"
  echo "[libero-fourway-altseed] seed42 standard report=${CURRENT_STD_REPORT}/comparison.md"
  echo "[libero-fourway-altseed] seed42 Plus DirectAlign report=${CURRENT_PLUS_DIRECT_REPORT}/comparison.md"
  echo "[libero-fourway-altseed] seed${ALT_EVAL_SEED} standard report=${ALT_STD_REPORT}/comparison.md"
  echo "[libero-fourway-altseed] seed${ALT_EVAL_SEED} Plus pair reports are under each method run evaluation directory"
fi
