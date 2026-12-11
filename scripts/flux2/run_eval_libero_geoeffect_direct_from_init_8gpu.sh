#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_direct_alignment_from_init_30k}"

if [[ -z "${DIRECT_ROOT:-}" ]]; then
  mapfile -t COMPLETED < <(
    find "${OUTPUT_ROOT}" -mindepth 2 -maxdepth 2 -type f -name run_status.txt \
      -exec grep -l '^status=completed$' {} \; | xargs -r -n1 dirname | xargs -r ls -1dt
  )
  [[ "${#COMPLETED[@]}" -gt 0 ]] || {
    echo "[libero-direct-align-eval:error] no completed run under ${OUTPUT_ROOT}" >&2
    exit 2
  }
  DIRECT_ROOT="${COMPLETED[0]}"
fi
DIRECT_ROOT="$(cd "${DIRECT_ROOT}" && pwd)"
DIRECT_ID="$(basename "${DIRECT_ROOT}")"

BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
IMAGEWAM_CKPT="${IMAGEWAM_CKPT:-${BASE_RUN}/checkpoints/weights/step_030000.pt}"
DIRECT_CKPT="${DIRECT_CKPT:-${DIRECT_ROOT}/checkpoints/weights/step_030000.pt}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_geoeffect_historical_nonperfect13_tasks.list}"
EXPECTED_TASK_COUNT=13
NUM_TRIALS="${NUM_TRIALS:-25}"
TRIAL_START="${TRIAL_START:-25}"
NUM_GPUS=8
EVAL_SEED=42
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_geoeffect_direct_alignment}"
REPORT_DIR="${REPORT_DIR:-${DIRECT_ROOT}/evaluation}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

fail() { echo "[libero-direct-align-eval:error] $*" >&2; exit 2; }
for path in "${IMAGEWAM_CKPT}" "${DIRECT_CKPT}" "${DATASET_STATS}" "${TASK_FILE}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] || fail "expected 13 tasks, found ${task_count}"
[[ "$(nvidia-smi -L | wc -l)" -eq 8 ]] || fail "expected eight visible GPUs"

mkdir -p "${REPORT_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${REPORT_DIR}/eval_launcher.log") 2>&1
export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC
export QWEN_CACHE_DIR LIBERO_WORKER_ENV_SOURCE WORKER_PYTHON_BIN PYTHON_BIN
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_BENCHMARK_PROVIDER=libero

declare -A CKPTS=([imagewam]="${IMAGEWAM_CKPT}" [direct_alignment]="${DIRECT_CKPT}")
declare -A RESULTS=()

resolve_result_dir() {
  local run_id="$1"
  local -a summaries=()
  mapfile -t summaries < <(find "${EVAL_ROOT}" -mindepth 2 -maxdepth 3 -type f -path "*/${run_id}/summary.json" -size +0c -print)
  [[ "${#summaries[@]}" -eq 1 ]] && dirname "${summaries[0]}"
}

is_complete() {
  local result_dir="$1"
  [[ -n "${result_dir}" ]] || return 1
  "${PYTHON_BIN}" scripts/analysis/target3d_eval_manifest.py inspect \
    --result-dir "${result_dir}" --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline >/dev/null 2>&1
}

run_arm() {
  local arm="$1"
  local checkpoint="${CKPTS[${arm}]}"
  local run_id="${DIRECT_ID}-hard13-t${TRIAL_START}-$((TRIAL_START + NUM_TRIALS - 1))-${arm}"
  local result_dir
  result_dir="$(resolve_result_dir "${run_id}")"
  if is_complete "${result_dir}"; then
    echo "[libero-direct-align-eval] reuse arm=${arm} dir=${result_dir}"
    RESULTS["${arm}"]="${result_dir}"
    return
  fi
  (
    cd "${REPO_ROOT}"
    TASK=libero_flux2_klein_4b_base_imagewam CKPT_PATH="${checkpoint}" \
    DATASET_STATS_PATH="${DATASET_STATS}" NUM_GPUS="${NUM_GPUS}" \
    MAX_TASKS_PER_GPU=1 CHUNK_SIZE=1 NUM_TRIALS="${NUM_TRIALS}" \
      bash "${SCRIPT_DIR}/run_eval_flux2_libero.sh" \
        EVALUATION.output_dir="${EVAL_ROOT}/${run_id}" \
        EVALUATION.trial_start="${TRIAL_START}" \
        EVALUATION.mask_provider=none EVALUATION.save_rollout_video=false \
        EVALUATION.visualize_future_video=false \
        ++EVALUATION.action_mode=baseline MULTIRUN.task_file="${TASK_FILE}" \
        seed="${EVAL_SEED}"
  ) 2>&1 | tee "${REPORT_DIR}/logs/eval_${arm}.log"
  result_dir="$(resolve_result_dir "${run_id}")"
  is_complete "${result_dir}" || fail "incomplete arm=${arm}: ${result_dir:-unresolved}"
  RESULTS["${arm}"]="${result_dir}"
  printf '%s\n' "${result_dir}" >"${REPORT_DIR}/${arm}_result_dir.txt"
}

run_arm imagewam
run_arm direct_alignment
"${PYTHON_BIN}" scripts/analysis/compare_libero_policy_arms.py \
  --arm "direct_alignment=${RESULTS[direct_alignment]}" \
  --arm "imagewam=${RESULTS[imagewam]}" \
  --expected-task-file "${TASK_FILE}" --expected-trials "${NUM_TRIALS}" \
  --expected-trial-start "${TRIAL_START}" \
  --protocol-name "LIBERO teacher-free direct alignment from-init control" \
  --output-json "${REPORT_DIR}/comparison.json" \
  --output-md "${REPORT_DIR}/comparison.md"
cat >"${REPORT_DIR}/eval_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
imagewam_result=${RESULTS[imagewam]}
direct_alignment_result=${RESULTS[direct_alignment]}
comparison=${REPORT_DIR}/comparison.json
EOF
echo "[libero-direct-align-eval] complete report=${REPORT_DIR}/comparison.md"
