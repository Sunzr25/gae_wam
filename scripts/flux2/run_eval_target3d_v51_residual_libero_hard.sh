#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
STATUS_TOOL="${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py"
COMPARE_TOOL="${REPO_ROOT}/scripts/analysis/compare_target3d_v51_residual_eval.py"
CONTRACT_TOOL="${REPO_ROOT}/scripts/analysis/resolve_target_action_checkpoint_contract.py"
EVAL_DRIVER="${V51_EVAL_DRIVER:-${SCRIPT_DIR}/run_target3d_j4_retry_eval.sh}"

V51_STAGE="${V51_STAGE:-proof}"
case "${V51_STAGE}" in
  proof)
    DEFAULT_RUN_ID="target3d-v51-residual-proof-libero-seed42-r1"
    DEFAULT_STEP="005000"
    DEFAULT_TASK="libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam"


    DEFAULT_TRIAL_START=13
    ;;
  final)
    DEFAULT_RUN_ID="target3d-v51-residual-libero-seed42-r1"
    DEFAULT_STEP="030000"
    DEFAULT_TASK="libero_flux2_klein_4b_target3d_v51_residual_imagewam"

    DEFAULT_TRIAL_START=18
    ;;
  *)
    echo "[v51-eval:error] V51_STAGE must be proof or final; got ${V51_STAGE}" >&2
    exit 2
    ;;
esac

DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/target3d/libero/${DEFAULT_RUN_ID}}"
CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_${DEFAULT_STEP}.pt}"
DATASET_STATS_PATH="${DATASET_STATS_PATH:-${RUN_DIR}/dataset_stats.json}"
TASK="${TASK:-${DEFAULT_TASK}}"


CHECKPOINT_RUN_CONFIG="${CHECKPOINT_RUN_CONFIG:-}"

TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_target3d_reliability_hard_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-8}"
NUM_TRIALS="${NUM_TRIALS:-5}"
TRIAL_START="${TRIAL_START:-${DEFAULT_TRIAL_START}}"
NUM_GPUS="${NUM_GPUS:-8}"
CHUNK_SIZE="${CHUNK_SIZE:-1}"
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
TASK_SUITE_NAMES="${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
ACTION_HORIZON="${ACTION_HORIZON:-16}"
REPLAN_STEPS="${REPLAN_STEPS:-12}"
V51_ACTION="${V51_ACTION:-core}"
for numeric_name in EXPECTED_TASK_COUNT NUM_TRIALS TRIAL_START NUM_GPUS CHUNK_SIZE MAX_TASKS_PER_GPU ACTION_HORIZON REPLAN_STEPS; do
  numeric_value="${!numeric_name}"
  if [[ ! "${numeric_value}" =~ ^[0-9]+$ ]]; then
    echo "[v51-eval:error] ${numeric_name} must be a non-negative integer; got ${numeric_value}" >&2
    exit 2
  fi
done
if (( EXPECTED_TASK_COUNT <= 0 || NUM_TRIALS <= 0 || NUM_GPUS <= 0 ||
      CHUNK_SIZE <= 0 || MAX_TASKS_PER_GPU <= 0 || ACTION_HORIZON <= 0 ||
      REPLAN_STEPS <= 0 )); then
  echo "[v51-eval:error] task/trial/GPU/chunk/action protocol counts must be positive" >&2
  exit 2
fi
if (( TRIAL_START + NUM_TRIALS > 50 )); then
  echo "[v51-eval:error] LIBERO trial range exceeds the 50 fixed initial states: start=${TRIAL_START} count=${NUM_TRIALS}" >&2
  exit 2
fi
V51_ID="${V51_ID:-target3d-v51-${V51_STAGE}-${V51_ACTION}-hard-trials${TRIAL_START}-$((TRIAL_START + NUM_TRIALS - 1))-$(date -u +%Y%m%d_%H%M%S)}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v51_residual_hard}"
SAVE_ROLLOUT_VIDEO="${SAVE_ROLLOUT_VIDEO:-false}"
EVAL_SEED="${EVAL_SEED:-42}"
LATENCY_WARMUP_REPLANS="${LATENCY_WARMUP_REPLANS:-5}"
LATENCY_MEASURE_REPLANS="${LATENCY_MEASURE_REPLANS:-100}"
MUJOCO_GL="${MUJOCO_GL:-osmesa}"
PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"


UTILITY_AUC_APPROVED="${UTILITY_AUC_APPROVED:-false}"
case "${UTILITY_AUC_APPROVED}" in
  1|true|TRUE|yes|YES|on|ON) UTILITY_AUC_APPROVED=true ;;
  0|false|FALSE|no|NO|off|OFF) UTILITY_AUC_APPROVED=false ;;
  *)
    echo "[v51-eval:error] UTILITY_AUC_APPROVED must be true or false; got ${UTILITY_AUC_APPROVED}" >&2
    exit 2
    ;;
esac
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-false}"
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
export DRY_RUN="${DRY_RUN:-false}"

case "${V51_ACTION}" in
  off|current|routed|ungated|core|all|compare) ;;
  *)
    echo "[v51-eval:error] V51_ACTION must be off, current, routed, ungated, core, all, or compare; got ${V51_ACTION}" >&2
    exit 2
    ;;
esac

checkpoint_tag() {
  local value="$1" relative tag
  if [[ "${value}" == */runs/* ]]; then
    relative="${value#*/runs/}"
    tag="${relative%%/checkpoints/*}"
    printf '%s\n' "${tag//\//_}"
  else
    tag="$(basename -- "${value}")"
    printf '%s\n' "${tag%.*}"
  fi
}

CKPT_TAG="$(checkpoint_tag "${CKPT_PATH}")"
MODE_ROOT="${EVAL_ROOT}/${CKPT_TAG}"
OFF_DIR="${MODE_ROOT}/${V51_ID}-off"
CURRENT_DIR="${MODE_ROOT}/${V51_ID}-current"
ROUTED_DIR="${MODE_ROOT}/${V51_ID}-routed"
UNGATED_DIR="${MODE_ROOT}/${V51_ID}-ungated"
REPORT_DIR="${EVAL_ROOT}/reports/${V51_ID}"
LAUNCH_DIR="${EVAL_ROOT}/_launch/${V51_ID}"
STATUS_JSON="${LAUNCH_DIR}/run_status.json"
CONTRACT_REPORT="${LAUNCH_DIR}/checkpoint_action_contract.json"
CONTRACT_OVERRIDES_FILE="${LAUNCH_DIR}/checkpoint_action_contract.overrides"
TASK_COUNT="${EXPECTED_TASK_COUNT}"
ARM_EXPECTED_EPISODES=$((EXPECTED_TASK_COUNT * NUM_TRIALS))
CHECKPOINT_FINGERPRINT=""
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

mode_dir() {
  case "$1" in
    off) echo "${OFF_DIR}" ;;
    current) echo "${CURRENT_DIR}" ;;
    routed) echo "${ROUTED_DIR}" ;;
    ungated) echo "${UNGATED_DIR}" ;;
    *) return 2 ;;
  esac
}

requested_modes() {
  case "${V51_ACTION}" in
    off|current|routed|ungated) echo "${V51_ACTION}" ;;
    core) printf '%s\n' off current ungated ;;
    all|compare) printf '%s\n' off current routed ungated ;;
  esac
}

status_action_mode() {
  case "${V51_ACTION}" in
    core|all) echo multiple ;;
    compare) echo compare ;;
    *) echo "${V51_ACTION}" ;;
  esac
}

utility_runtime_gate_for_mode() {


  case "$1" in
    routed) echo true ;;
    off|current|ungated) echo false ;;
    *) return 2 ;;
  esac
}

launcher_utility_runtime_gate_policy() {
  case "${V51_ACTION}" in
    routed) echo true ;;
    off|current|ungated|core) echo false ;;
    all|compare) echo routed_only ;;
  esac
}

status_expected_episodes() {
  local modes=0
  while IFS= read -r _; do modes=$((modes + 1)); done < <(requested_modes)
  echo "$((modes * ARM_EXPECTED_EPISODES))"
}

audit_args() {
  local mode="$1" output_dir="$2"
  local -a args=(
    inspect \
    --result-dir "${output_dir}" \
    --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" \
    --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --require-target-diagnostics \
    --expected-action-mode "${mode}"
  )
  if [[ -n "${CHECKPOINT_FINGERPRINT}" ]]; then
    args+=(--expected-checkpoint-fingerprint "${CHECKPOINT_FINGERPRINT}")
  fi
  printf '%s\0' "${args[@]}"
}

arm_progress() {
  local mode="$1" output_dir
  output_dir="$(mode_dir "${mode}")"
  local -a args=()
  mapfile -d '' -t args < <(audit_args "${mode}" "${output_dir}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" \
    --allow-incomplete --field completed_episodes 2>/dev/null || echo 0
}

arm_complete() {
  local mode="$1" output_dir
  output_dir="$(mode_dir "${mode}")"
  local -a args=()
  mapfile -d '' -t args < <(audit_args "${mode}" "${output_dir}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null
}

write_arm_status() {
  local mode="$1" run_status="$2" completed="$3" exit_code="${4:-}" message="${5:-}"
  local output_dir status_file utility_runtime_gate
  output_dir="$(mode_dir "${mode}")"
  status_file="${output_dir}/run_status.json"
  utility_runtime_gate="$(utility_runtime_gate_for_mode "${mode}")"
  local -a args=(
    write --status-file "${status_file}" --run-id "${V51_ID}-${mode}"
    --run-status "${run_status}" --action-mode "${mode}"
    --expected-episodes "${ARM_EXPECTED_EPISODES}"
    --completed-episodes "${completed}"
    --result-dir "policy=${output_dir}"
    --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}"
    --metadata action_route=residual
    --metadata legacy_target_kv=false
    --metadata legacy_target_film=false
    --metadata future_action_routing=false
    --metadata "target_action_utility_runtime_gate_enabled=${utility_runtime_gate}"
    --metadata "utility_auc_approved=${UTILITY_AUC_APPROVED}"
    --metadata "action_horizon=${ACTION_HORIZON}"
    --metadata "replan_steps=${REPLAN_STEPS}"
    --metadata "v51_stage=${V51_STAGE}"
  )
  [[ -f "${CKPT_PATH}" ]] && args+=(--checkpoint "policy=${CKPT_PATH}")
  [[ -n "${exit_code}" ]] && args+=(--exit-code "${exit_code}")
  [[ -n "${message}" ]] && args+=(--message "${message}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null
}

status_completed_episodes() {
  local total=0 mode
  while IFS= read -r mode; do
    total=$((total + $(arm_progress "${mode}")))
  done < <(requested_modes)
  echo "${total}"
}

write_launcher_status() {
  local run_status="$1" exit_code="${2:-}" message="${3:-}"
  local -a args=(
    write --status-file "${STATUS_JSON}" --run-id "${V51_ID}"
    --run-status "${run_status}" --action-mode "$(status_action_mode)"
    --expected-episodes "$(status_expected_episodes)"
    --completed-episodes "$(status_completed_episodes)"
    --fingerprint-mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}"
    --metadata action_route=residual
    --metadata legacy_target_kv=false
    --metadata legacy_target_film=false
    --metadata future_action_routing=false
    --metadata "target_action_utility_runtime_gate_enabled=$(launcher_utility_runtime_gate_policy)"
    --metadata "utility_auc_approved=${UTILITY_AUC_APPROVED}"
    --metadata "action_horizon=${ACTION_HORIZON}"
    --metadata "replan_steps=${REPLAN_STEPS}"
    --metadata "v51_stage=${V51_STAGE}"
  )
  local mode
  while IFS= read -r mode; do
    args+=(--result-dir "${mode}=$(mode_dir "${mode}")")
  done < <(requested_modes)
  [[ -f "${CKPT_PATH}" ]] && args+=(--checkpoint "policy=${CKPT_PATH}")
  [[ -n "${exit_code}" ]] && args+=(--exit-code "${exit_code}")
  [[ -n "${message}" ]] && args+=(--message "${message}")
  "${PYTHON_BIN}" "${STATUS_TOOL}" "${args[@]}" >/dev/null
}

finish_launcher() {
  local rc=$?
  trap - EXIT
  local run_status="${FINAL_RUN_STATUS}" message=""
  if [[ "${rc}" -ne 0 ]]; then
    run_status=failed
    message="V5.1 residual launcher or completeness audit failed"
  elif [[ "${V51_ACTION}" == compare && "${run_status}" == completed ]]; then
    run_status=completed
  elif ! is_execute; then
    run_status=preflight
    message="commands were printed but no rollout was executed"
  elif [[ "${run_status}" != completed ]]; then
    rc=4
    run_status=failed
    message="launcher returned without a completed episode audit"
  fi
  write_launcher_status "${run_status}" "${rc}" "${message}" || true
  {
    echo "run_status=${run_status}"
    echo "exit_code=${rc}"
    echo "v51_stage=${V51_STAGE}"
    echo "action_mode=$(status_action_mode)"
    echo "expected_episodes=$(status_expected_episodes)"
    echo "completed_episodes=$(status_completed_episodes)"
    echo "checkpoint_fingerprint=${CHECKPOINT_FINGERPRINT}"
    echo "action_route=residual"
    echo "legacy_target_kv=false"
    echo "legacy_target_film=false"
    echo "future_action_routing=false"
    echo "target_action_utility_runtime_gate_enabled=$(launcher_utility_runtime_gate_policy)"
    echo "utility_auc_approved=${UTILITY_AUC_APPROVED}"
    echo "action_horizon=${ACTION_HORIZON}"
    echo "replan_steps=${REPLAN_STEPS}"
    echo "report=${REPORT_DIR}/comparison.md"
  } > "${LAUNCH_DIR}/run_status.txt"
  exit "${rc}"
}
trap finish_launcher EXIT

for required in "${CKPT_PATH}" "${DATASET_STATS_PATH}" "${TASK_FILE}" "${STATUS_TOOL}" "${COMPARE_TOOL}" "${CONTRACT_TOOL}" "${EVAL_DRIVER}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[v51-eval:error] missing required file: ${required}" >&2
    exit 2
  fi
done


contract_command=(
  "${PYTHON_BIN}" "${CONTRACT_TOOL}"
  --checkpoint "${CKPT_PATH}"
  --runtime-config-dir "${REPO_ROOT}/configs"
  --task "${TASK}"
  --output-json "${CONTRACT_REPORT}"
)
if [[ -n "${CHECKPOINT_RUN_CONFIG}" ]]; then
  contract_command+=(--run-config "${CHECKPOINT_RUN_CONFIG}")
fi
if ! "${contract_command[@]}" > "${CONTRACT_OVERRIDES_FILE}"; then
  echo "[v51-eval:error] checkpoint action contract preflight failed" >&2
  exit 2
fi
mapfile -t TARGET_ACTION_CONTRACT_OVERRIDES < "${CONTRACT_OVERRIDES_FILE}"
if (( ${#TARGET_ACTION_CONTRACT_OVERRIDES[@]} == 0 )); then
  echo "[v51-eval:error] checkpoint action contract produced no Hydra overrides" >&2
  exit 2
fi
echo "[v51-eval] checkpoint action contract=${CONTRACT_REPORT}"

TASK_COUNT="$("${PYTHON_BIN}" - "${TASK_FILE}" <<'PY'
from pathlib import Path
import sys

tasks = []
for number, raw in enumerate(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines(), 1):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 2 or not fields[0] or not fields[1].isdigit():
        raise SystemExit(f"Malformed task line {sys.argv[1]}:{number}: {raw!r}")
    tasks.append((fields[0], int(fields[1])))
if len(tasks) != len(set(tasks)):
    raise SystemExit(f"Duplicate tasks in {sys.argv[1]}")
print(len(tasks))
PY
)"
if [[ "${TASK_COUNT}" -ne "${EXPECTED_TASK_COUNT}" ]]; then
  echo "[v51-eval:error] expected ${EXPECTED_TASK_COUNT} tasks, found ${TASK_COUNT}: ${TASK_FILE}" >&2
  exit 2
fi
ARM_EXPECTED_EPISODES=$((TASK_COUNT * NUM_TRIALS))
CHECKPOINT_FINGERPRINT="$(
  "${PYTHON_BIN}" "${STATUS_TOOL}" fingerprint "${CKPT_PATH}" \
    --mode "${CHECKPOINT_FINGERPRINT_MODE:-sampled}" --field id
)"

if [[ "${V51_ACTION}" == routed || "${V51_ACTION}" == all ]]; then
  if is_execute && ! is_true "${UTILITY_AUC_APPROVED}"; then
    echo "[v51-eval:error] routed execution is locked. Set UTILITY_AUC_APPROVED=true only after an independent held-out utility AUC >= 0.70 audit for checkpoint ${CHECKPOINT_FINGERPRINT}." >&2
    exit 2
  elif ! is_true "${UTILITY_AUC_APPROVED}"; then
    echo "[v51-eval:preflight] routed is locked for execution until UTILITY_AUC_APPROVED=true; commands are still printed for review."
  fi
fi

if is_execute; then
  write_launcher_status executing
else
  write_launcher_status preflight "" "commands are preflight-only; rollout was not started"
fi

check_osmesa() {
  if [[ "${MUJOCO_GL:-osmesa}" != osmesa && "${PYOPENGL_PLATFORM:-osmesa}" != osmesa ]]; then
    return
  fi
  "${PYTHON_BIN}" - <<'PY'
import ctypes.util
if ctypes.util.find_library("OSMesa") is None:
    raise SystemExit("[v51-eval:error] OSMesa is not discoverable")
PY
}
if [[ "${V51_ACTION}" != compare ]]; then
  check_osmesa
fi

print_command() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
}

run_mode() {
  local mode="$1" output_dir completed utility_runtime_gate
  output_dir="$(mode_dir "${mode}")"
  utility_runtime_gate="$(utility_runtime_gate_for_mode "${mode}")"
  completed="$(arm_progress "${mode}")"
  if arm_complete "${mode}"; then
    write_arm_status "${mode}" completed "${ARM_EXPECTED_EPISODES}" 0
    echo "[v51-eval] complete mode=${mode} episodes=${ARM_EXPECTED_EPISODES} dir=${output_dir}"
    return 0
  fi


  if is_execute && [[ "${EXPECTED_TASK_COUNT}" -eq 1 && "${completed}" -eq 0 ]] && \
     find "${output_dir}" -type f -name 'gpu*_task*_results.json' -print -quit \
       2>/dev/null | grep -q .; then
    local rejected_dir
    rejected_dir="${output_dir}.rejected.$(date -u '+%Y%m%dT%H%M%SZ').$$"
    mv "${output_dir}" "${rejected_dir}"
    echo "[v51-eval] archived unusable zero-progress result: ${rejected_dir}"
  fi

  local -a command=(
    env
    "DATA_ROOT=${DATA_ROOT}"
    "OUTPUT_ROOT=${OUTPUT_ROOT}"
    "MODEL_ROOT=${MODEL_ROOT}"
    "FLUX2_SRC=${FLUX2_SRC}"
    "FLUX2_MODEL_PATH=${FLUX2_MODEL_PATH}"
    "FLUX2_AE_MODEL_PATH=${FLUX2_AE_MODEL_PATH}"
    "FLUX2_QWEN3_MODEL_SPEC=${FLUX2_QWEN3_MODEL_SPEC}"
    "ACTION_INIT=${ACTION_INIT}"
    "QWEN_CACHE_DIR=${QWEN_CACHE_DIR}"
    "MASK_SIDECAR_DIR=${MASK_SIDECAR_DIR}"
    "GEOMETRY_SIDECAR_DIR=${GEOMETRY_SIDECAR_DIR}"
    "TASK=${TASK}"
    "CKPT_PATH=${CKPT_PATH}"
    "DATASET_STATS_PATH=${DATASET_STATS_PATH}"
    "NUM_GPUS=${NUM_GPUS}"
    "NUM_TRIALS=${NUM_TRIALS}"
    "CHUNK_SIZE=${CHUNK_SIZE}"
    "MAX_TASKS_PER_GPU=${MAX_TASKS_PER_GPU}"
    "TASK_SUITE_NAMES=${TASK_SUITE_NAMES}"
    "ACTION_HORIZON=${ACTION_HORIZON}"
    "REPLAN_STEPS=${REPLAN_STEPS}"
    "MUJOCO_GL=${MUJOCO_GL}"
    "PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM}"
    "LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH}"
    "LIBERO_WORKER_ENV_SOURCE=${LIBERO_WORKER_ENV_SOURCE}"
    "WORKER_PYTHON_BIN=${WORKER_PYTHON_BIN}"
    J4_ACTION=eval
    bash "${EVAL_DRIVER}"
    "EVALUATION.output_dir=${output_dir}"
    EVALUATION.mask_provider=none
    EVALUATION.visualize_future_video=false
    "EVALUATION.save_rollout_video=${SAVE_ROLLOUT_VIDEO}"
    "EVALUATION.trial_start=${TRIAL_START}"
    "EVALUATION.target3d_runtime.latency_warmup_replans=${LATENCY_WARMUP_REPLANS}"
    "EVALUATION.target3d_runtime.latency_measure_replans=${LATENCY_MEASURE_REPLANS}"
    EVALUATION.target3d_runtime.allow_initial_mask=false
    "++EVALUATION.action_mode=${mode}"
    "++EVALUATION.checkpoint_fingerprint=${CHECKPOINT_FINGERPRINT}"
    ++EVALUATION.action_route=residual
    "++EVALUATION.utility_auc_approved=${UTILITY_AUC_APPROVED}"
    "++EVALUATION.utility_auc_approval_checkpoint_fingerprint=${CHECKPOINT_FINGERPRINT}"
    "MULTIRUN.task_file=${TASK_FILE}"
    model.target_module.enabled=true
    "${TARGET_ACTION_CONTRACT_OVERRIDES[@]}"
    "model.target_module.target_action_mode=${mode}"
    "model.target_module.target_action_utility_runtime_gate_enabled=${utility_runtime_gate}"
    "seed=${EVAL_SEED}"
  )

  echo "[v51-eval] stage=${V51_STAGE} mode=${mode} checkpoint=${CKPT_PATH}"
  echo "[v51-eval] tasks=${TASK_FILE} trials=${TRIAL_START}..$((TRIAL_START + NUM_TRIALS - 1))"
  echo "[v51-eval] output=${output_dir}"
  if ! is_execute; then
    mkdir -p "${output_dir}"
    write_arm_status "${mode}" preflight "${completed}" "" \
      "command was printed; rollout was not started"
    print_command "${command[@]}"
    return 0
  fi

  mkdir -p "${output_dir}"
  write_arm_status "${mode}" executing "${completed}"
  if "${command[@]}"; then
    :
  else
    local rc=$?
    completed="$(arm_progress "${mode}")"
    write_arm_status "${mode}" failed "${completed}" "${rc}" \
      "evaluation driver failed" || true
    return "${rc}"
  fi
  if ! arm_complete "${mode}"; then
    completed="$(arm_progress "${mode}")"
    write_arm_status "${mode}" failed "${completed}" 4 \
      "episode completeness audit failed" || true
    return 4
  fi
  write_arm_status "${mode}" completed "${ARM_EXPECTED_EPISODES}" 0
}

compare_modes() {
  local scope="$1" mode
  local -a modes=(off current ungated)
  if [[ "${scope}" == full ]]; then
    modes=(off current routed ungated)
  fi
  for mode in "${modes[@]}"; do
    arm_complete "${mode}"
  done
  local -a command=(
    "${PYTHON_BIN}" "${COMPARE_TOOL}"
    --off-dir "${OFF_DIR}" \
    --current-dir "${CURRENT_DIR}" \
    --ungated-dir "${UNGATED_DIR}" \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials "${NUM_TRIALS}" \
    --expected-trial-start "${TRIAL_START}" \
    --expected-eval-seed "${EVAL_SEED}" \
    --expected-action-horizon "${ACTION_HORIZON}" \
    --expected-replan-steps "${REPLAN_STEPS}" \
    --output-json "${REPORT_DIR}/comparison.json" \
    --output-md "${REPORT_DIR}/comparison.md"
  )
  if [[ "${scope}" == full ]]; then
    command+=(--routed-dir "${ROUTED_DIR}")
  fi
  "${command[@]}"
}

echo "[v51-eval] id=${V51_ID} stage=${V51_STAGE} action=${V51_ACTION} gpus=${NUM_GPUS}"
case "${V51_ACTION}" in
  off|current|routed|ungated)
    run_mode "${V51_ACTION}"
    if is_execute; then FINAL_RUN_STATUS=completed; fi
    ;;
  core)
    for mode in off current ungated; do run_mode "${mode}"; done
    if is_execute; then
      compare_modes core
      FINAL_RUN_STATUS=completed
    else
      echo "[v51-eval:preflight] core comparison skipped because rollout execution is disabled"
    fi
    ;;
  all)
    for mode in off current routed ungated; do run_mode "${mode}"; done
    if is_execute; then
      compare_modes full
      FINAL_RUN_STATUS=completed
    else
      echo "[v51-eval:preflight] comparison skipped because rollout execution is disabled"
    fi
    ;;
  compare)
    compare_modes full
    FINAL_RUN_STATUS=completed
    ;;
esac
echo "[v51-eval] report=${REPORT_DIR}/comparison.md"
