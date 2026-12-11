#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_weight_sweeps}"

if [[ -z "${SWEEP_ROOT:-}" ]]; then
  mapfile -t COMPLETED_SWEEPS < <(
    find "${GEOEFFECT_RUN_ROOT}" -mindepth 2 -maxdepth 2 -type f \
      -name run_status.txt -exec grep -l '^status=completed$' {} \; \
      | xargs -r -n1 dirname | xargs -r ls -1dt
  )
  if [[ "${#COMPLETED_SWEEPS[@]}" -eq 0 ]]; then
    echo "[libero-geoeffect-lw-eval:error] no completed sweep under ${GEOEFFECT_RUN_ROOT}" >&2
    exit 2
  fi
  SWEEP_ROOT="${COMPLETED_SWEEPS[0]}"
fi
SWEEP_ROOT="$(cd "${SWEEP_ROOT}" && pwd)"
SWEEP_ID="$(basename "${SWEEP_ROOT}")"

STEPS="${STEPS:-2500}"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"
LABELS=(w0p01 w0p02 w0p05)
WEIGHTS=(0.01 0.02 0.05)
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_geoeffect_historical_nonperfect13_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-13}"
NUM_TRIALS="${NUM_TRIALS:-25}"
TRIAL_START="${TRIAL_START:-25}"
NUM_GPUS=8
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-1}"
EVAL_SEED="${EVAL_SEED:-42}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_geoeffect_weight_sweep}"
REPORT_DIR="${REPORT_DIR:-${SWEEP_ROOT}/evaluation}"

BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

fail() {
  echo "[libero-geoeffect-lw-eval:error] $*" >&2
  exit 2
}

for index in "${!LABELS[@]}"; do
  checkpoint="${SWEEP_ROOT}/${LABELS[${index}]}/checkpoints/weights/${STEP_TAG}.pt"
  [[ -s "${checkpoint}" ]] || fail "missing checkpoint: ${checkpoint}"
done
for path in \
  "${DATASET_STATS}" "${TASK_FILE}" "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] \
  || fail "expected ${EXPECTED_TASK_COUNT} tasks, found ${task_count}: ${TASK_FILE}"
visible_gpus="$(nvidia-smi -L | wc -l)"
[[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"

mkdir -p "${REPORT_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${REPORT_DIR}/eval_launcher.log") 2>&1

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC
export QWEN_CACHE_DIR LIBERO_WORKER_ENV_SOURCE WORKER_PYTHON_BIN PYTHON_BIN
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_BENCHMARK_PROVIDER=libero

declare -A RESULT_DIRS=()

resolve_result_dir() {
  local run_id="$1"
  local -a summaries=()
  mapfile -t summaries < <(
    find "${EVAL_ROOT}" -mindepth 2 -maxdepth 3 -type f \
      -path "*/${run_id}/summary.json" -size +0c -print
  )
  if [[ "${#summaries[@]}" -eq 1 ]]; then
    dirname "${summaries[0]}"
  fi
}

is_complete() {
  local result_dir="$1"
  [[ -n "${result_dir}" ]] || return 1
  "${PYTHON_BIN}" scripts/analysis/target3d_eval_manifest.py inspect \
    --result-dir "${result_dir}" \
    --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" \
    --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline >/dev/null 2>&1
}

run_arm() {
  local label="$1"
  local checkpoint="${SWEEP_ROOT}/${label}/checkpoints/weights/${STEP_TAG}.pt"
  local run_id="${SWEEP_ID}-hard13-t${TRIAL_START}-$((TRIAL_START + NUM_TRIALS - 1))-${label}"
  local result_dir
  result_dir="$(resolve_result_dir "${run_id}")"
  if is_complete "${result_dir}"; then
    echo "[libero-geoeffect-lw-eval] reuse arm=${label} dir=${result_dir}"
    RESULT_DIRS["${label}"]="${result_dir}"
    return
  fi

  echo "[libero-geoeffect-lw-eval] arm=${label} checkpoint=${checkpoint}"
  (
    cd "${REPO_ROOT}"
    TASK=libero_flux2_klein_4b_base_imagewam \
    CKPT_PATH="${checkpoint}" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU}" \
    CHUNK_SIZE="${CHUNK_SIZE}" \
    NUM_TRIALS="${NUM_TRIALS}" \
      bash "${SCRIPT_DIR}/run_eval_flux2_libero.sh" \
        EVALUATION.output_dir="${EVAL_ROOT}/${run_id}" \
        EVALUATION.trial_start="${TRIAL_START}" \
        EVALUATION.mask_provider=none \
        EVALUATION.save_rollout_video=false \
        EVALUATION.visualize_future_video=false \
        ++EVALUATION.action_mode=baseline \
        MULTIRUN.task_file="${TASK_FILE}" \
        seed="${EVAL_SEED}"
  ) 2>&1 | tee "${REPORT_DIR}/logs/eval_${label}.log"

  result_dir="$(resolve_result_dir "${run_id}")"
  is_complete "${result_dir}" \
    || fail "arm=${label} returned without a complete result: ${result_dir:-unresolved}"
  RESULT_DIRS["${label}"]="${result_dir}"
  printf '%s\n' "${result_dir}" > "${REPORT_DIR}/${label}_result_dir.txt"
}

for label in "${LABELS[@]}"; do
  run_arm "${label}"
done

compare_args=()
for index in "${!LABELS[@]}"; do
  label="${LABELS[${index}]}"
  compare_args+=(--arm "${label}=${RESULT_DIRS[${label}]}" --selection-weight "${label}=${WEIGHTS[${index}]}")
done
"${PYTHON_BIN}" scripts/analysis/compare_libero_policy_arms.py \
  "${compare_args[@]}" \
  --expected-task-file "${TASK_FILE}" \
  --expected-trials "${NUM_TRIALS}" \
  --expected-trial-start "${TRIAL_START}" \
  --protocol-name "LIBERO GeoEffect loss-weight preliminary screen" \
  --output-json "${REPORT_DIR}/comparison.json" \
  --output-md "${REPORT_DIR}/comparison.md"

recommended_weight="$("${PYTHON_BIN}" - "${REPORT_DIR}/comparison.json" <<'PY'
import json
import sys
print(json.load(open(sys.argv[1], encoding="utf-8"))["selection"]["recommended_weight"])
PY
)"
printf 'status=completed\nfinished_at=%s\nrecommended_weight=%s\ncomparison=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${recommended_weight}" \
  "${REPORT_DIR}/comparison.json" > "${REPORT_DIR}/eval_status.txt"
echo "[libero-geoeffect-lw-eval] complete recommended_weight=${recommended_weight} report=${REPORT_DIR}/comparison.md"
