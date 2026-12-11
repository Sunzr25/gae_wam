#!/usr/bin/env bash
set -euo pipefail


umask 022
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs"
BASE_RUN_ID="libero-imagewam-paper-repro-e10-seed42-r1"
DIRECT_RUN_ID="libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1"
ONLY2D_RUN_ID="libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2"
FULL_RUN_ID="libero-full-state-align-paper-matched-e10-lw0p02-seed42-r1"
TASK_FILE="${REPO_ROOT}/artifacts/libero_plus/protocol/full10030_v1/tasks.list"
LOG_ROOT="${REPO_ROOT}/artifacts/launcher_logs/libero_plus_remaining_seed43_44"

fail() { echo "[libero-plus-remaining:error] $*" >&2; exit 2; }
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" == 8 ]] || fail "this job requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -r "${TASK_FILE}" ]] || fail "task protocol is not readable: ${TASK_FILE}"

SPECS=(
  "44|directalign|DirectAlign|${DIRECT_RUN_ID}"
  "44|only2d|GeoEffect 2D-only|${ONLY2D_RUN_ID}"
  "43|full-state-align|FullStateAlign|${FULL_RUN_ID}"
  "44|full-state-align|FullStateAlign|${FULL_RUN_ID}"
)


for run_id in "${BASE_RUN_ID}" "${DIRECT_RUN_ID}" "${ONLY2D_RUN_ID}" "${FULL_RUN_ID}"; do
  for relative in checkpoints/weights/step_034720.pt dataset_stats.json; do
    path="${RUNS_ROOT}/${run_id}/${relative}"
    [[ -r "${path}" && -s "${path}" ]] || fail "missing/unreadable input: ${path}"
  done
done
[[ -r "${RUNS_ROOT}/${FULL_RUN_ID}/run_status.txt" ]] || fail "FullAlign completion receipt is unreadable"
grep -qx 'status=completed' "${RUNS_ROOT}/${FULL_RUN_ID}/run_status.txt" || fail "FullAlign training is incomplete"
grep -qx 'optimizer_steps=34720' "${RUNS_ROOT}/${FULL_RUN_ID}/run_status.txt" || fail "FullAlign is not the final paper-matched run"

for spec in "${SPECS[@]}"; do
  IFS='|' read -r eval_seed label display_name run_id <<<"${spec}"
  eval_root="${REPO_ROOT}/evaluate_results/libero_plus_fourway_eval_seed${eval_seed}_full10030"
  pair_id="libero-plus-fourway-eval-seed${eval_seed}-full10030-r1"
  for path in \
    "${eval_root}/${run_id}" \
    "${eval_root}/_launch/${pair_id}-${label}" \
    "${RUNS_ROOT}/${run_id}/evaluation/libero_plus_full10030_eval_seed${eval_seed}"; do
    mkdir -p "${path}" || fail "cannot create output directory: ${path}"
    [[ -w "${path}" && -x "${path}" ]] || fail "output directory is not writable: ${path}"
  done
done
for path in "${REPO_ROOT}/run_libero_manager.log" "${REPO_ROOT}/eval_libero_single.log"; do
  [[ -w "${path}" ]] || fail "Hydra log is not writable: ${path}"
done
mkdir -p "${LOG_ROOT}" || fail "launcher log directory is not writable: ${LOG_ROOT}"
LAUNCH_LOG="${LOG_ROOT}/$(date -u +%Y%m%dT%H%M%SZ)-uid$(id -u)-pid$$.log"
exec > >(tee -a "${LAUNCH_LOG}") 2>&1
echo "[libero-plus-remaining] uid=$(id -u) host=$(hostname) launch_log=${LAUNCH_LOG}"
echo "[libero-plus-remaining] eval only: seed44 DirectAlign -> seed44 2D-only -> seed43 FullAlign -> seed44 FullAlign"

# Numba otherwise tries to cache inside the root-owned shared virtualenv.
TASK_CACHE_ROOT="/tmp/libero-plus-remaining-uid$(id -u)"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${TASK_CACHE_ROOT}/numba}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TASK_CACHE_ROOT}/matplotlib}"
# The interactive image may inherit another user's shared XDG cache path.
export XDG_CACHE_HOME="${TASK_CACHE_ROOT}/xdg"
mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"
[[ -w "${NUMBA_CACHE_DIR}" ]] || fail "Numba cache is not writable: ${NUMBA_CACHE_DIR}"
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  bash "${REPO_ROOT}/scripts/setup/_install_libero_plus_env.sh"
fi

PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" - "${REPO_ROOT}" "${RUNS_ROOT}/${BASE_RUN_ID}" "${TASK_FILE}" <<'PY'
import json
import sys
from pathlib import Path
from compare_target3d_paired_eval import _load_expected_tasks, _load_results

repo, baseline, tasks = map(Path, sys.argv[1:])
expected = set(_load_expected_tasks(tasks))
assert len(expected) == 10030
for seed in (43, 44):
    pair = f"libero-plus-fourway-eval-seed{seed}-full10030-r1"
    root = repo / f"evaluate_results/libero_plus_fourway_eval_seed{seed}_full10030"
    pointer = root / "_launch" / f"{pair}-imagewam" / "resolved_result_dir.txt"
    result = Path(pointer.read_text().strip())
    summary = json.loads((result / "summary.json").read_text())
    assert Path(summary["ckpt"]).resolve() == (baseline / "checkpoints/weights/step_034720.pt").resolve()
    rows = _load_results(result)
    assert set(rows) == expected, (seed, "incomplete baseline")
    assert {r.get("evaluation_seed") for r in rows.values()} == {seed}
    assert all(r.get("total_episodes") == 1 and r.get("trial_ids") == [0] for r in rows.values())
    assert not summary.get("failed_tasks"), (seed, "baseline has failed tasks")
    print(f"[libero-plus-remaining] retained ImageWAM seed={seed}: 10030/10030 PASS")
PY

if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  "${PYTHON_BIN}" - <<'PY'
import torch
count = torch.cuda.device_count()
if count != 8:
    raise SystemExit(f"This command must run inside the allocated 8-GPU job; visible GPUs={count}")
print("[libero-plus-remaining] visible GPUs=8")
PY
fi

for spec in "${SPECS[@]}"; do
  IFS='|' read -r eval_seed label display_name run_id <<<"${spec}"
  eval_root="${REPO_ROOT}/evaluate_results/libero_plus_fourway_eval_seed${eval_seed}_full10030"
  pair_id="libero-plus-fourway-eval-seed${eval_seed}-full10030-r1"
  method_root="${RUNS_ROOT}/${run_id}"
  report_root="${method_root}/evaluation/libero_plus_full10030_eval_seed${eval_seed}"
  actions=(method)
  [[ "${PREFLIGHT_ONLY}" == true ]] || actions+=(compare)
  for action in "${actions[@]}"; do
    echo "[libero-plus-remaining] seed=${eval_seed} method=${display_name} action=${action}"
    env NUM_GPUS=8 PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
      EVAL_ACTION="${action}" EVAL_SEED="${eval_seed}" \
      PAIR_ID="${pair_id}" EVAL_ROOT="${eval_root}" \
      BASE_ROOT="${RUNS_ROOT}/${BASE_RUN_ID}" \
      BASE_CKPT="${RUNS_ROOT}/${BASE_RUN_ID}/checkpoints/weights/step_034720.pt" \
      BASE_STATS="${RUNS_ROOT}/${BASE_RUN_ID}/dataset_stats.json" \
      BASE_ID="${pair_id}-imagewam" \
      METHOD_RUN_ID="${run_id}" METHOD_ROOT="${method_root}" \
      METHOD_CKPT="${method_root}/checkpoints/weights/step_034720.pt" \
      METHOD_STATS="${method_root}/dataset_stats.json" METHOD_ID="${pair_id}-${label}" \
      METHOD_LABEL="${display_name}" REPORT_ROOT="${report_root}" \
      bash "${SCRIPT_DIR}/run_eval_libero_plus_geoeffect_paper_matched_full10030_8gpu.sh"
  done
  echo "[libero-plus-remaining] report=${report_root}/comparison.md"
done

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-plus-remaining] preflight PASS; no rollout or training started"
else
  echo "[libero-plus-remaining] COMPLETE: four requested evaluations and paired reports"
fi
