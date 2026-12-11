#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export REPO_ROOT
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
export CKPT_PATH="${CKPT_PATH:-${OUTPUT_ROOT}/target3d/libero/target3d-v2-libero-seed42/checkpoints/weights/step_008000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${OUTPUT_ROOT}/target3d/libero/target3d-v2-libero-seed42/dataset_stats.json}"

export TASK="${TASK:-libero_flux2_klein_4b_target3d_v2_imagewam}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export NUM_GPUS="${NUM_GPUS:-8}"
export NUM_TRIALS="${NUM_TRIALS:-5}"
export TRIAL_START="${TRIAL_START:-3}"
export MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
export CHUNK_SIZE="${CHUNK_SIZE:-1}"
export TASK_SUITE_NAMES="${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
export ACTION_HORIZON="${ACTION_HORIZON:-16}"
export REPLAN_STEPS="${REPLAN_STEPS:-12}"
export EVAL_SEED="${EVAL_SEED:-42}"
export LATENCY_WARMUP_REPLANS="${LATENCY_WARMUP_REPLANS:-5}"
export LATENCY_MEASURE_REPLANS="${LATENCY_MEASURE_REPLANS:-100}"
export EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-8}"

export RELIABILITY_LOW="${RELIABILITY_LOW:-0.20}"
export RELIABILITY_HIGH="${RELIABILITY_HIGH:-0.55}"
export RELIABILITY_FLOOR="${RELIABILITY_FLOOR:-0.0}"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

TRIPLET_ACTION="${TRIPLET_ACTION:-all}"
TARGET_ACTION_MODE="${TARGET_ACTION_MODE:-current_future}"
TRIPLET_ID="${TRIPLET_ID:-target3d-v2-rg-hard-$(date -u +%Y%m%d_%H%M%S)}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_target3d_reliability_hard_tasks.list}"
SAVE_ROLLOUT_VIDEO="${SAVE_ROLLOUT_VIDEO:-false}"
MIDDLE_TAG="${MIDDLE_TAG:-v2}"
ROUTED_TAG="${ROUTED_TAG:-rg}"
OFF_DISPLAY_LABEL="${OFF_DISPLAY_LABEL:-Target3D off}"
MIDDLE_DISPLAY_LABEL="${MIDDLE_DISPLAY_LABEL:-Target3D-v2 ungated}"
ROUTED_DISPLAY_LABEL="${ROUTED_DISPLAY_LABEL:-Target3D-v2 reliability-gated}"
REPORT_TITLE="${REPORT_TITLE:-Target3D-v2 reliability-gated held-out evaluation}"
STATUS_TOOL="${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py"

case "${TARGET_ACTION_MODE}" in
  off|current|future|current_future) ;;
  *)
    echo "[target3d-rg:error] TARGET_ACTION_MODE must be off, current, future, or current_future; got ${TARGET_ACTION_MODE}" >&2
    exit 2
    ;;
esac

if [ ! -f "${TASK_FILE}" ]; then
  echo "[target3d-rg:error] TASK_FILE is not a file: ${TASK_FILE}" >&2
  exit 2
fi

TASK_COUNT="$("${PYTHON_BIN}" - "${TASK_FILE}" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
tasks = []
for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 2 or not fields[0] or not fields[1].isdigit():
        raise SystemExit(f"Malformed task line {path}:{line_number}: {raw_line!r}")
    tasks.append((fields[0], int(fields[1])))
if len(set(tasks)) != len(tasks):
    raise SystemExit(f"Duplicate tasks in {path}")
print(len(tasks))
PY
)"
if [ "${TASK_COUNT}" -ne "${EXPECTED_TASK_COUNT}" ]; then
  echo "[target3d-rg:error] expected ${EXPECTED_TASK_COUNT} tasks, found ${TASK_COUNT}: ${TASK_FILE}" >&2
  exit 2
fi

CKPT_TAG="$("${PYTHON_BIN}" - "${CKPT_PATH}" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
parts = path.parts
if "runs" in parts:
    runs_index = len(parts) - 1 - tuple(reversed(parts)).index("runs")
    try:
        checkpoints_index = parts.index("checkpoints", runs_index + 1)
    except ValueError:
        checkpoints_index = min(runs_index + 3, len(parts))
    run_parts = parts[runs_index + 1 : checkpoints_index]
    if len(run_parts) < 2:
        raise SystemExit(f"Cannot derive checkpoint tag from {path}")
    print("_".join(run_parts))
else:
    print(path.stem)
PY
)"

TRIPLET_FAMILY="${TRIPLET_FAMILY:-target3d_v2_reliability}"
TRIPLET_ROOT="${TRIPLET_ROOT:-${REPO_ROOT}/evaluate_results/${TRIPLET_FAMILY}/${CKPT_TAG}}"
OFF_OUTPUT_DIR="${OFF_OUTPUT_DIR:-${TRIPLET_ROOT}/${TRIPLET_ID}-off}"
V2_OUTPUT_DIR="${V2_OUTPUT_DIR:-${TRIPLET_ROOT}/${TRIPLET_ID}-${MIDDLE_TAG}}"
RG_OUTPUT_DIR="${RG_OUTPUT_DIR:-${TRIPLET_ROOT}/${TRIPLET_ID}-${ROUTED_TAG}}"
COMPARISON_JSON="${COMPARISON_JSON:-${TRIPLET_ROOT}/${TRIPLET_ID}-comparison.json}"
COMPARISON_MD="${COMPARISON_MD:-${TRIPLET_ROOT}/${TRIPLET_ID}-comparison.md}"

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

check_osmesa() {
  if [[ "${MUJOCO_GL}" != "osmesa" && "${PYOPENGL_PLATFORM}" != "osmesa" ]]; then
    return
  fi
  "${PYTHON_BIN}" - <<'PY'
import ctypes.util

library = ctypes.util.find_library("OSMesa")
if library is None:
    raise SystemExit("OSMesa is not discoverable; install Ubuntu package libosmesa6.")
print(f"[target3d-rg] OSMesa={library}")
PY
}

run_mode() {
  local mode="$1"
  local output_dir="$2"
  shift 2
  local target_enabled
  local reliability_enabled
  local action_mode
  case "${mode}" in
    off) target_enabled=false; reliability_enabled=false; action_mode=off ;;
    v2) target_enabled=true; reliability_enabled=false; action_mode="${TARGET_ACTION_MODE}" ;;
    rg) target_enabled=true; reliability_enabled=true; action_mode="${TARGET_ACTION_MODE}" ;;
    *) echo "[target3d-rg:error] invalid mode: ${mode}" >&2; return 2 ;;
  esac

  if [[ "${action_mode}" == "off" ]]; then
    target_enabled=false
    reliability_enabled=false
  fi

  local expected_episodes=$((TASK_COUNT * NUM_TRIALS))
  local status_file="${output_dir}/run_status.json"
  local run_status=preflight
  local -a status_metadata_args=()
  local -a eval_mode_overrides=()
  if [[ "${action_mode}" == future ]]; then
    status_metadata_args+=(--metadata legacy_future_gate=geometry_only)
    eval_mode_overrides+=(++EVALUATION.legacy_future_gate=geometry_only)
  fi
  is_execute && run_status=executing
  mkdir -p "${output_dir}"
  "${PYTHON_BIN}" "${STATUS_TOOL}" write \
    --status-file "${status_file}" \
    --run-id "${TRIPLET_ID}-${mode}" \
    --run-status "${run_status}" \
    --action-mode "${action_mode}" \
    --expected-episodes "${expected_episodes}" \
    --completed-episodes 0 \
    --checkpoint "policy=${CKPT_PATH}" \
    --result-dir "policy=${output_dir}" \
    --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" \
    "${status_metadata_args[@]}" \
    --message "$([[ "${run_status}" == preflight ]] && echo 'commands are preflight-only; rollout was not started' || echo 'rollout is executing')" \
    >/dev/null

  local checkpoint_fingerprint
  checkpoint_fingerprint="$(
    "${PYTHON_BIN}" "${STATUS_TOOL}" fingerprint "${CKPT_PATH}" \
      --mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" --field id
  )"
  local -a audit_args=(
    inspect
    --result-dir "${output_dir}"
    --task-file "${TASK_FILE}"
    --num-trials "${NUM_TRIALS}"
    --trial-start "${TRIAL_START}"
    --expected-task-count "${EXPECTED_TASK_COUNT}"
    --expected-action-mode "${action_mode}"
    --expected-checkpoint-fingerprint "${checkpoint_fingerprint}"
  )
  [[ "${target_enabled}" == "true" ]] && audit_args+=(--require-target-diagnostics)

  echo "[target3d-rg] mode=${mode} action_mode=${action_mode} target=${target_enabled} reliability=${reliability_enabled}"
  echo "[target3d-rg] checkpoint=${CKPT_PATH} tasks=${TASK_FILE} trials=${TRIAL_START}..$((TRIAL_START + NUM_TRIALS - 1))"
  echo "[target3d-rg] output=${output_dir}"
  if NUM_GPUS="${NUM_GPUS}" J4_ACTION=eval bash "${SCRIPT_DIR}/run_target3d_j4_retry_eval.sh" \
    EVALUATION.output_dir="${output_dir}" \
    EVALUATION.mask_provider=none \
    EVALUATION.visualize_future_video=false \
    EVALUATION.save_rollout_video="${SAVE_ROLLOUT_VIDEO}" \
    EVALUATION.trial_start="${TRIAL_START}" \
    EVALUATION.target3d_runtime.latency_warmup_replans="${LATENCY_WARMUP_REPLANS}" \
    EVALUATION.target3d_runtime.latency_measure_replans="${LATENCY_MEASURE_REPLANS}" \
    ++EVALUATION.action_mode="${action_mode}" \
    ++EVALUATION.checkpoint_fingerprint="${checkpoint_fingerprint}" \
    "${eval_mode_overrides[@]}" \
    MULTIRUN.task_file="${TASK_FILE}" \
    model.target_module.enabled="${target_enabled}" \
    ++model.target_module.target_action_mode="${action_mode}" \
    model.target_module.target_reliability_gate_enabled="${reliability_enabled}" \
    model.target_module.target_reliability_low="${RELIABILITY_LOW}" \
    model.target_module.target_reliability_high="${RELIABILITY_HIGH}" \
    model.target_module.target_reliability_floor="${RELIABILITY_FLOOR}" \
    model.target_module.target_reliability_apply_to_kv=true \
    model.target_module.target_reliability_apply_to_film=true \
    seed="${EVAL_SEED}" \
    "$@"; then
    :
  else
    local rc=$?
    local completed_episodes
    completed_episodes="$(
      "${PYTHON_BIN}" "${STATUS_TOOL}" "${audit_args[@]}" \
        --allow-incomplete --field completed_episodes 2>/dev/null || echo 0
    )"
    "${PYTHON_BIN}" "${STATUS_TOOL}" write \
      --status-file "${status_file}" --run-id "${TRIPLET_ID}-${mode}" \
      --run-status failed --action-mode "${action_mode}" \
      --expected-episodes "${expected_episodes}" --completed-episodes "${completed_episodes}" \
      --checkpoint "policy=${CKPT_PATH}" --result-dir "policy=${output_dir}" \
      --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" \
      "${status_metadata_args[@]}" \
      --exit-code "${rc}" --message "evaluation launcher failed" >/dev/null || true
    return "${rc}"
  fi

  if is_execute; then
    if ! "${PYTHON_BIN}" "${STATUS_TOOL}" "${audit_args[@]}" >/dev/null; then
      "${PYTHON_BIN}" "${STATUS_TOOL}" write \
        --status-file "${status_file}" --run-id "${TRIPLET_ID}-${mode}" \
        --run-status failed --action-mode "${action_mode}" \
        --expected-episodes "${expected_episodes}" \
        --completed-episodes "$(
          "${PYTHON_BIN}" "${STATUS_TOOL}" "${audit_args[@]}" \
            --allow-incomplete --field completed_episodes
        )" \
        --checkpoint "policy=${CKPT_PATH}" --result-dir "policy=${output_dir}" \
        --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" \
        "${status_metadata_args[@]}" \
        --exit-code 4 --message "episode completeness audit failed" >/dev/null || true
      return 4
    fi
    "${PYTHON_BIN}" "${STATUS_TOOL}" write \
      --status-file "${status_file}" --run-id "${TRIPLET_ID}-${mode}" \
      --run-status completed --action-mode "${action_mode}" \
      --expected-episodes "${expected_episodes}" --completed-episodes "${expected_episodes}" \
      --checkpoint "policy=${CKPT_PATH}" --result-dir "policy=${output_dir}" \
      --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" \
      "${status_metadata_args[@]}" \
      --exit-code 0 >/dev/null
  fi
}

compare_triplet() {
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_target3d_reliability_eval.py" \
    --off-dir "${OFF_OUTPUT_DIR}" \
    --v2-dir "${V2_OUTPUT_DIR}" \
    --rg-dir "${RG_OUTPUT_DIR}" \
    --output-json "${COMPARISON_JSON}" \
    --output-md "${COMPARISON_MD}" \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials "${NUM_TRIALS}" \
    --expected-trial-start "${TRIAL_START}" \
    --off-label "${OFF_DISPLAY_LABEL}" \
    --middle-label "${MIDDLE_DISPLAY_LABEL}" \
    --routed-label "${ROUTED_DISPLAY_LABEL}" \
    --report-title "${REPORT_TITLE}"
}

echo "[target3d-rg] action=${TRIPLET_ACTION} id=${TRIPLET_ID} gpus=${NUM_GPUS}"
check_osmesa

case "${TRIPLET_ACTION}" in
  off) run_mode off "${OFF_OUTPUT_DIR}" "$@" ;;
  v2) run_mode v2 "${V2_OUTPUT_DIR}" "$@" ;;
  rg) run_mode rg "${RG_OUTPUT_DIR}" "$@" ;;
  all)
    run_mode off "${OFF_OUTPUT_DIR}" "$@"
    run_mode v2 "${V2_OUTPUT_DIR}" "$@"
    run_mode rg "${RG_OUTPUT_DIR}" "$@"
    if is_execute; then
      compare_triplet
    fi
    ;;
  compare) compare_triplet ;;
  *)
    echo "[target3d-rg:error] TRIPLET_ACTION must be off, v2, rg, all, or compare; got ${TRIPLET_ACTION}" >&2
    exit 2
    ;;
esac

echo "[target3d-rg] off=${OFF_OUTPUT_DIR}"
echo "[target3d-rg] ${MIDDLE_TAG}=${V2_OUTPUT_DIR}"
echo "[target3d-rg] ${ROUTED_TAG}=${RG_OUTPUT_DIR}"
echo "[target3d-rg] comparison=${COMPARISON_MD}"
