#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

BASE_RUN_DIR="${BASE_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
V5_RUN_DIR="${V5_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-joint-libero-formal-s42-r1}"
BASE_CKPT="${BASE_CKPT:-${BASE_RUN_DIR}/checkpoints/weights/step_030000.pt}"
BASE_STATS="${BASE_STATS:-${BASE_RUN_DIR}/dataset_stats.json}"
V5_CKPT="${V5_CKPT:-${V5_RUN_DIR}/checkpoints/weights/step_030000.pt}"
V5_STATS="${V5_STATS:-${V5_RUN_DIR}/dataset_stats.json}"

TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_all_40_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-40}"
NUM_TRIALS="${NUM_TRIALS:-5}"
TRIAL_START="${TRIAL_START:-13}"
NUM_GPUS="${NUM_GPUS:-8}"


CHUNK_SIZE="${CHUNK_SIZE:-1}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
FULL_ACTION="${FULL_ACTION:-both}"
TARGET_ACTION_MODE="${TARGET_ACTION_MODE:-current_future}"
FULL_ID="${FULL_ID:-target3d-v5-vs-matched-full40-trials13-17-$(date -u +%Y%m%d_%H%M%S)}"
FULL_ROOT="${FULL_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v5_full40_matched}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-false}"
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
export DRY_RUN="${DRY_RUN:-false}"

case "${TARGET_ACTION_MODE}" in
  off|current|future|current_future) ;;
  *)
    echo "[full40:error] TARGET_ACTION_MODE must be off, current, future, or current_future; got ${TARGET_ACTION_MODE}" >&2
    exit 2
    ;;
esac

checkpoint_tag() {
  "${PYTHON_BIN}" - "$1" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
parts = path.parts
if "runs" not in parts:
    print(path.stem)
    raise SystemExit(0)
runs_index = len(parts) - 1 - tuple(reversed(parts)).index("runs")
try:
    checkpoints_index = parts.index("checkpoints", runs_index + 1)
except ValueError:
    checkpoints_index = min(runs_index + 3, len(parts))
print("_".join(parts[runs_index + 1 : checkpoints_index]))
PY
}

BASE_TAG="$(checkpoint_tag "${BASE_CKPT}")"
V5_TAG="$(checkpoint_tag "${V5_CKPT}")"
BASE_ID="${FULL_ID}-baseline"
V5_ID="${FULL_ID}-v5-routed"
BASE_DIR="${FULL_ROOT}/${BASE_TAG}/${BASE_ID}"
V5_DIR="${FULL_ROOT}/${V5_TAG}/${V5_ID}"
REPORT_DIR="${FULL_ROOT}/reports/${FULL_ID}"
LAUNCH_DIR="${FULL_ROOT}/_launch/${FULL_ID}"
STATUS_TOOL="${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py"
STATUS_JSON="${LAUNCH_DIR}/run_status.json"
ARM_EXPECTED_EPISODES=$((EXPECTED_TASK_COUNT * NUM_TRIALS))
BASE_CKPT_FINGERPRINT=""
V5_CKPT_FINGERPRINT=""
FINAL_RUN_STATUS=""
mkdir -p "${LAUNCH_DIR}"
exec > >(tee -a "${LAUNCH_DIR}/launcher.log") 2>&1

is_true() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

is_execute() {
  is_true "${TARGET3D_EXECUTE}" &&
    ! is_true "${PREFLIGHT_ONLY}" &&
    ! is_true "${DRY_RUN}"
}

status_action_mode() {
  case "${FULL_ACTION}" in
    baseline) echo baseline ;;
    v5) echo "${TARGET_ACTION_MODE}" ;;
    compare) echo compare ;;
    both) echo multiple ;;
    *) echo multiple ;;
  esac
}

status_expected_episodes() {
  case "${FULL_ACTION}" in
    baseline|v5) echo "${ARM_EXPECTED_EPISODES}" ;;
    compare|both) echo "$((2 * ARM_EXPECTED_EPISODES))" ;;
    *) echo 0 ;;
  esac
}

result_progress() {
  local result_dir="$1" require_target="$2" action_mode="$3" fingerprint="$4"
  local -a args=(
    inspect --result-dir "${result_dir}" --task-file "${TASK_FILE}"
    --num-trials "${NUM_TRIALS}" --trial-start "${TRIAL_START}"
    --expected-task-count "${EXPECTED_TASK_COUNT}"
    --expected-action-mode "${action_mode}"
    --allow-incomplete --field completed_episodes
  )
  [[ -n "${fingerprint}" ]] && args+=(--expected-checkpoint-fingerprint "${fingerprint}")
  [[ "${require_target}" == true ]] && args+=(--require-target-diagnostics)
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" 2>/dev/null || echo 0
}

status_completed_episodes() {
  local baseline=0 v5=0
  case "${FULL_ACTION}" in
    baseline|compare|both)
      baseline="$(result_progress "${BASE_DIR}" false baseline "${BASE_CKPT_FINGERPRINT}")"
      ;;
  esac
  case "${FULL_ACTION}" in
    v5|compare|both)
      local require_v5=true
      [[ "${TARGET_ACTION_MODE}" == off ]] && require_v5=false
      v5="$(result_progress "${V5_DIR}" "${require_v5}" "${TARGET_ACTION_MODE}" "${V5_CKPT_FINGERPRINT}")"
      ;;
  esac
  echo "$((baseline + v5))"
}

write_json_status() {
  local run_status="$1" exit_code="${2:-}" message="${3:-}"
  local completed
  completed="$(status_completed_episodes)"
  local -a args=(
    write --status-file "${STATUS_JSON}" --run-id "${FULL_ID}"
    --run-status "${run_status}" --action-mode "$(status_action_mode)"
    --expected-episodes "$(status_expected_episodes)"
    --completed-episodes "${completed}"
    --checkpoint "baseline=${BASE_CKPT}" --checkpoint "v5=${V5_CKPT}"
    --result-dir "baseline=${BASE_DIR}" --result-dir "v5=${V5_DIR}"
    --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}"
  )
  if [[ "${TARGET_ACTION_MODE}" == future && "${FULL_ACTION}" != baseline ]]; then
    args+=(--metadata legacy_future_gate=geometry_only)
  fi
  [[ -n "${exit_code}" ]] && args+=(--exit-code "${exit_code}")
  [[ -n "${message}" ]] && args+=(--message "${message}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null
}

write_status() {
  local rc=$?
  trap - EXIT
  local run_status="${FINAL_RUN_STATUS}" message=""
  if [[ "${rc}" -ne 0 ]]; then
    run_status=failed
    message="launcher or completeness audit failed"
  elif [[ "${FULL_ACTION}" == compare && "${run_status}" == completed ]]; then
    run_status=completed
  elif ! is_execute; then
    run_status=preflight
    message="commands were validated/printed but no rollout was executed"
  elif [[ "${run_status}" != completed ]]; then
    rc=4
    run_status=failed
    message="launcher returned without a completed episode audit"
  fi
  write_json_status "${run_status}" "${rc}" "${message}" || true
  local completed
  completed="$(status_completed_episodes)"
  {
    echo "run_status=${run_status}"
    echo "exit_code=${rc}"
    echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "full_id=${FULL_ID}"
    echo "action_mode=$(status_action_mode)"
    echo "expected_episodes=$(status_expected_episodes)"
    echo "completed_episodes=${completed}"
    echo "baseline_checkpoint_fingerprint=${BASE_CKPT_FINGERPRINT}"
    echo "v5_checkpoint_fingerprint=${V5_CKPT_FINGERPRINT}"
    if [[ "${TARGET_ACTION_MODE}" == future && "${FULL_ACTION}" != baseline ]]; then
      echo "legacy_future_gate=geometry_only"
    fi
    echo "baseline_dir=${BASE_DIR}"
    echo "v5_dir=${V5_DIR}"
    echo "report_dir=${REPORT_DIR}"
    echo "status_json=${STATUS_JSON}"
  } > "${LAUNCH_DIR}/run_status.txt"
  exit "${rc}"
}
trap write_status EXIT

if is_execute; then
  write_json_status executing
else
  write_json_status preflight "" "commands are preflight-only; rollout was not started"
fi

for required in "${BASE_CKPT}" "${BASE_STATS}" "${V5_CKPT}" "${V5_STATS}" "${TASK_FILE}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[full40:error] missing file: ${required}" >&2
    exit 2
  fi
done

BASE_CKPT_FINGERPRINT="$(
  "${PYTHON_BIN}" "${STATUS_TOOL}" fingerprint "${BASE_CKPT}" \
    --mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" --field id
)"
V5_CKPT_FINGERPRINT="$(
  "${PYTHON_BIN}" "${STATUS_TOOL}" fingerprint "${V5_CKPT}" \
    --mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" --field id
)"
write_json_status "$(is_execute && echo executing || echo preflight)"

result_complete() {
  local label="$1" result_dir="$2" require_target="$3" action_mode="$4" fingerprint="$5"
  local -a args=(
    inspect --result-dir "${result_dir}" --task-file "${TASK_FILE}"
    --num-trials "${NUM_TRIALS}" --trial-start "${TRIAL_START}"
    --expected-task-count "${EXPECTED_TASK_COUNT}"
    --expected-action-mode "${action_mode}"
    --expected-checkpoint-fingerprint "${fingerprint}"
  )
  [[ "${require_target}" == true ]] && args+=(--require-target-diagnostics)
  if "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null; then
    echo "[full40] complete ${label}: tasks=${EXPECTED_TASK_COUNT} episodes=${ARM_EXPECTED_EPISODES} dir=${result_dir}"
    return 0
  fi
  return 1
}

run_baseline() {
  if result_complete baseline "${BASE_DIR}" false baseline "${BASE_CKPT_FINGERPRINT}"; then
    return
  fi
  echo "[full40] evaluating strict matched baseline"
  EVAL_ID="${BASE_ID}" EVAL_ROOT="${FULL_ROOT}/${BASE_TAG}" \
  RUN_DIR="${BASE_RUN_DIR}" CKPT_PATH="${BASE_CKPT}" DATASET_STATS_PATH="${BASE_STATS}" \
  TASK_FILE="${TASK_FILE}" EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT}" \
  NUM_GPUS="${NUM_GPUS}" NUM_TRIALS="${NUM_TRIALS}" TRIAL_START="${TRIAL_START}" \
  CHUNK_SIZE="${CHUNK_SIZE}" MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU}" \
  SAVE_ROLLOUT_VIDEO=false \
  bash "${SCRIPT_DIR}/run_eval_target3d_v5_matched_base_libero_hard.sh"
  if is_execute; then
    result_complete baseline "${BASE_DIR}" false baseline "${BASE_CKPT_FINGERPRINT}"
  fi
}

run_v5() {
  local require_target=true
  [[ "${TARGET_ACTION_MODE}" == off ]] && require_target=false
  if result_complete v5-routed "${V5_DIR}" "${require_target}" "${TARGET_ACTION_MODE}" "${V5_CKPT_FINGERPRINT}"; then
    return
  fi
  echo "[full40] evaluating V5 reliability-routed"
  TRIPLET_ACTION=routed TARGET_ACTION_MODE="${TARGET_ACTION_MODE}" TRIPLET_ID="${FULL_ID}" \
  TRIPLET_ROOT="${FULL_ROOT}/${V5_TAG}" RG_OUTPUT_DIR="${V5_DIR}" \
  RUN_DIR="${V5_RUN_DIR}" CKPT_PATH="${V5_CKPT}" DATASET_STATS_PATH="${V5_STATS}" \
  TASK_FILE="${TASK_FILE}" EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT}" \
  NUM_GPUS="${NUM_GPUS}" NUM_TRIALS="${NUM_TRIALS}" TRIAL_START="${TRIAL_START}" \
  CHUNK_SIZE="${CHUNK_SIZE}" MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU}" \
  SAVE_ROLLOUT_VIDEO=false \
  bash "${SCRIPT_DIR}/run_eval_target3d_v5_joint_libero_hard.sh"
  if is_execute; then
    result_complete v5-routed "${V5_DIR}" "${require_target}" "${TARGET_ACTION_MODE}" "${V5_CKPT_FINGERPRINT}"
  fi
}

compare_results() {
  local require_target=true
  [[ "${TARGET_ACTION_MODE}" == off ]] && require_target=false
  result_complete baseline "${BASE_DIR}" false baseline "${BASE_CKPT_FINGERPRINT}"
  result_complete v5-routed "${V5_DIR}" "${require_target}" "${TARGET_ACTION_MODE}" "${V5_CKPT_FINGERPRINT}"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_target3d_matched_baseline_eval.py" \
    --method-dir "${V5_DIR}" \
    --baseline-dir "${BASE_DIR}" \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials "${NUM_TRIALS}" \
    --expected-trial-start "${TRIAL_START}" \
    --output-json "${REPORT_DIR}/comparison.json" \
    --output-md "${REPORT_DIR}/comparison.md"
}

echo "[full40] id=${FULL_ID} action=${FULL_ACTION} gpus=${NUM_GPUS}"
case "${FULL_ACTION}" in
  baseline)
    run_baseline
    if is_execute; then FINAL_RUN_STATUS=completed; fi
    ;;
  v5)
    run_v5
    if is_execute; then FINAL_RUN_STATUS=completed; fi
    ;;
  compare) compare_results; FINAL_RUN_STATUS=completed ;;
  both)
    run_baseline
    run_v5
    if is_execute; then
      compare_results
      FINAL_RUN_STATUS=completed
    else
      echo "[full40:preflight] executions disabled; comparison skipped"
    fi
    ;;
  *)
    echo "[full40:error] FULL_ACTION must be baseline, v5, compare, or both" >&2
    exit 2
    ;;
esac
echo "[full40] report=${REPORT_DIR}/comparison.md"
