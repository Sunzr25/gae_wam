#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

export FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"

export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
export GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"

RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
export CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_030000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${RUN_DIR}/dataset_stats.json}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v5_matched_base_imagewam}"

export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export NUM_GPUS="${NUM_GPUS:-8}"
export NUM_TRIALS="${NUM_TRIALS:-5}"
export TRIAL_START="${TRIAL_START:-13}"
export MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
export CHUNK_SIZE="${CHUNK_SIZE:-1}"
export TASK_SUITE_NAMES="${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
export ACTION_HORIZON="${ACTION_HORIZON:-16}"
export REPLAN_STEPS="${REPLAN_STEPS:-12}"
export EVAL_SEED="${EVAL_SEED:-42}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_target3d_reliability_hard_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-8}"
EVAL_ID="${EVAL_ID:-target3d-v5-matched-base-hard-trials13-17-$(date -u +%Y%m%d_%H%M%S)}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v5_matched_baseline}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${EVAL_ROOT}/${EVAL_ID}}"
SAVE_ROLLOUT_VIDEO="${SAVE_ROLLOUT_VIDEO:-false}"
SUMMARY_FILE=""
RESULT_OUTPUT_DIR=""
STATUS_TOOL="${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py"
STATUS_JSON="${EVAL_OUTPUT_DIR}/run_status.json"
EXPECTED_EPISODES=$((EXPECTED_TASK_COUNT * NUM_TRIALS))
COMPLETED_EPISODES=0
FINAL_RUN_STATUS=""
CHECKPOINT_FINGERPRINT=""

is_true() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

is_execute() {
  is_true "${TARGET3D_EXECUTE:-false}" &&
    ! is_true "${PREFLIGHT_ONLY:-false}" &&
    ! is_true "${DRY_RUN:-false}"
}

write_json_status() {
  local run_status="$1" exit_code="${2:-}" message="${3:-}"
  local -a args=(
    write
    --status-file "${STATUS_JSON}"
    --run-id "${EVAL_ID}"
    --run-status "${run_status}"
    --action-mode baseline
    --expected-episodes "${EXPECTED_EPISODES}"
    --completed-episodes "${COMPLETED_EPISODES}"
    --checkpoint "baseline=${CKPT_PATH}"
    --result-dir "baseline=${RESULT_OUTPUT_DIR:-${EVAL_OUTPUT_DIR}}"
    --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}"
  )
  [[ -n "${exit_code}" ]] && args+=(--exit-code "${exit_code}")
  [[ -n "${message}" ]] && args+=(--message "${message}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null
}

refresh_completed_episodes() {
  if [[ -z "${RESULT_OUTPUT_DIR}" && -d "${EVAL_ROOT}" ]]; then
    local -a candidates=()
    mapfile -t candidates < <(
      find "${EVAL_ROOT}" -mindepth 1 -maxdepth 3 -type d \
        -name "${EVAL_ID}" -print 2>/dev/null
    )
    if [[ "${#candidates[@]}" -eq 1 ]]; then
      RESULT_OUTPUT_DIR="${candidates[0]}"
    fi
  fi
  if [[ -f "${TASK_FILE}" && -n "${CHECKPOINT_FINGERPRINT}" ]]; then
    COMPLETED_EPISODES="$(
      "${PYTHON_BIN}" "${STATUS_TOOL}" inspect \
        --result-dir "${RESULT_OUTPUT_DIR:-${EVAL_OUTPUT_DIR}}" \
        --task-file "${TASK_FILE}" \
        --num-trials "${NUM_TRIALS}" \
        --trial-start "${TRIAL_START}" \
        --expected-task-count "${EXPECTED_TASK_COUNT}" \
        --expected-action-mode baseline \
        --expected-checkpoint-fingerprint "${CHECKPOINT_FINGERPRINT}" \
        --allow-incomplete --field completed_episodes 2>/dev/null || echo 0
    )"
  fi
}


mkdir -p "${EVAL_OUTPUT_DIR}"
exec > >(tee -a "${EVAL_OUTPUT_DIR}/launcher.log") 2>&1

write_run_status() {
  local rc=$?
  trap - EXIT
  refresh_completed_episodes || true
  local run_status="${FINAL_RUN_STATUS}"
  local message=""
  if [[ "${rc}" -ne 0 ]]; then
    run_status="failed"
    message="launcher exited before the completeness audit passed"
  elif ! is_execute; then
    run_status="preflight"
    message="commands were validated/printed but no rollout was executed"
  elif [[ "${run_status}" != "completed" ]]; then
    rc=4
    run_status="failed"
    message="launcher returned without a completed episode audit"
  fi
  write_json_status "${run_status}" "${rc}" "${message}" || true
  {
    echo "run_status=${run_status}"
    echo "exit_code=${rc}"
    echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "action_mode=baseline"
    echo "expected_episodes=${EXPECTED_EPISODES}"
    echo "completed_episodes=${COMPLETED_EPISODES}"
    echo "checkpoint_fingerprint=${CHECKPOINT_FINGERPRINT}"
    echo "output_dir=${EVAL_OUTPUT_DIR}"
    echo "result_dir=${RESULT_OUTPUT_DIR}"
    echo "summary_file=${SUMMARY_FILE}"
  } > "${EVAL_OUTPUT_DIR}/run_status.txt"
  if [[ "${rc}" -ne 0 ]]; then
    echo "[matched-base-eval:error] failed with exit_code=${rc}; log=${EVAL_OUTPUT_DIR}/launcher.log" >&2
  fi
  exit "${rc}"
}
trap write_run_status EXIT

if is_execute; then
  write_json_status executing
else
  write_json_status preflight "" "commands are preflight-only; rollout was not started"
fi

require_file() {
  local path="$1"
  if [[ ! -f "${path}" ]]; then
    echo "[matched-base-eval:error] missing file: ${path}" >&2
    exit 2
  fi
}

require_file "${CKPT_PATH}"
require_file "${DATASET_STATS_PATH}"
require_file "${TASK_FILE}"

CHECKPOINT_FINGERPRINT="$(
  "${PYTHON_BIN}" "${STATUS_TOOL}" fingerprint "${CKPT_PATH}" \
    --mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" --field id
)"

TASK_COUNT="$(awk '
  /^[[:space:]]*($|#)/ { next }
  { count += 1 }
  END { print count + 0 }
' "${TASK_FILE}")"
if [[ "${TASK_COUNT}" -ne "${EXPECTED_TASK_COUNT}" ]]; then
  echo "[matched-base-eval:error] expected ${EXPECTED_TASK_COUNT} tasks, found ${TASK_COUNT}: ${TASK_FILE}" >&2
  exit 2
fi

"${PYTHON_BIN}" - <<'PY'
import ctypes.util

library = ctypes.util.find_library("OSMesa")
if library is None:
    raise SystemExit("[matched-base-eval:error] OSMesa is not discoverable")
print(f"[matched-base-eval] OSMesa={library}")
PY

echo "[matched-base-eval] checkpoint=${CKPT_PATH}"
echo "[matched-base-eval] task=${TASK}"
echo "[matched-base-eval] tasks=${TASK_FILE}"
echo "[matched-base-eval] trials=${TRIAL_START}..$((TRIAL_START + NUM_TRIALS - 1))"
echo "[matched-base-eval] output=${EVAL_OUTPUT_DIR}"

cd "${REPO_ROOT}"
NUM_GPUS="${NUM_GPUS}" J4_ACTION=eval \
  bash "${SCRIPT_DIR}/run_target3d_j4_retry_eval.sh" \
    EVALUATION.output_dir="${EVAL_OUTPUT_DIR}" \
    EVALUATION.mask_provider=none \
    EVALUATION.visualize_future_video=false \
    EVALUATION.save_rollout_video="${SAVE_ROLLOUT_VIDEO}" \
    EVALUATION.trial_start="${TRIAL_START}" \
    ++EVALUATION.action_mode=baseline \
    ++EVALUATION.checkpoint_fingerprint="${CHECKPOINT_FINGERPRINT}" \
    MULTIRUN.task_file="${TASK_FILE}" \
    seed="${EVAL_SEED}" \
    "$@"

if is_execute; then


  mapfile -t SUMMARY_CANDIDATES < <(
    find "${EVAL_ROOT}" -mindepth 2 -maxdepth 3 -type f \
      -path "*/${EVAL_ID}/summary.json" -size +0c -print
  )
  if [[ "${#SUMMARY_CANDIDATES[@]}" -ne 1 ]]; then
    echo "[matched-base-eval:error] expected one non-empty summary for EVAL_ID=${EVAL_ID}, found ${#SUMMARY_CANDIDATES[@]}" >&2
    exit 3
  fi
  SUMMARY_FILE="${SUMMARY_CANDIDATES[0]}"
  RESULT_OUTPUT_DIR="$(dirname "${SUMMARY_FILE}")"
  printf '%s\n' "${RESULT_OUTPUT_DIR}" > "${EVAL_OUTPUT_DIR}/resolved_result_dir.txt"
  "${PYTHON_BIN}" "${STATUS_TOOL}" inspect \
    --result-dir "${RESULT_OUTPUT_DIR}" \
    --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" \
    --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline \
    --expected-checkpoint-fingerprint "${CHECKPOINT_FINGERPRINT}" >/dev/null
  COMPLETED_EPISODES="${EXPECTED_EPISODES}"
  FINAL_RUN_STATUS=completed
  write_json_status completed 0
  echo "[matched-base-eval] completed summary=${SUMMARY_FILE}"
fi
