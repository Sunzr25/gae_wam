#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero}"

if [[ -z "${SCREEN_ROOT:-}" ]]; then
  mapfile -t COMPLETED_SCREENS < <(
    find "${GEOEFFECT_RUN_ROOT}" -mindepth 2 -maxdepth 2 -type f \
      -name run_status.txt -exec grep -l '^status=completed$' {} \; \
      | xargs -r -n1 dirname | xargs -r ls -1dt
  )
  if [[ "${#COMPLETED_SCREENS[@]}" -eq 0 ]]; then
    echo "[libero-geoeffect-eval:error] no completed screen found under ${GEOEFFECT_RUN_ROOT}" >&2
    exit 2
  fi
  SCREEN_ROOT="${COMPLETED_SCREENS[0]}"
fi
SCREEN_ROOT="$(cd "${SCREEN_ROOT}" && pwd)"
SCREEN_ID="$(basename "${SCREEN_ROOT}")"

STEP_TAG="${STEP_TAG:-step_002500}"
IMAGEWAM_CKPT="${IMAGEWAM_CKPT:-${SCREEN_ROOT}/gae_wam/checkpoints/weights/${STEP_TAG}.pt}"
GEOEFFECT_2D_CKPT="${GEOEFFECT_2D_CKPT:-${SCREEN_ROOT}/geoeffect_2d/checkpoints/weights/${STEP_TAG}.pt}"
GEOEFFECT_2D3D_CKPT="${GEOEFFECT_2D3D_CKPT:-${SCREEN_ROOT}/geoeffect_2d3d/checkpoints/weights/${STEP_TAG}.pt}"
BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"

TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_geoeffect_historical_nonperfect13_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-13}"
NUM_TRIALS="${NUM_TRIALS:-25}"
TRIAL_START="${TRIAL_START:-25}"
NUM_GPUS=8
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
CHUNK_SIZE=1
EVAL_SEED=42
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_geoeffect_screen}"
REPORT_DIR="${REPORT_DIR:-${SCREEN_ROOT}/evaluation}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

fail() {
  echo "[libero-geoeffect-eval:error] $*" >&2
  exit 2
}

for path in \
  "${IMAGEWAM_CKPT}" "${GEOEFFECT_2D_CKPT}" "${GEOEFFECT_2D3D_CKPT}" \
  "${DATASET_STATS}" "${TASK_FILE}" "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

TASK_COUNT="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${TASK_COUNT}" -eq "${EXPECTED_TASK_COUNT}" ]] \
  || fail "expected ${EXPECTED_TASK_COUNT} tasks, found ${TASK_COUNT}: ${TASK_FILE}"

VISIBLE_GPUS="$(nvidia-smi -L | wc -l)"
[[ "${VISIBLE_GPUS}" -eq 8 ]] || fail "expected eight visible GPUs, found ${VISIBLE_GPUS}"

mkdir -p "${REPORT_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${REPORT_DIR}/eval_launcher.log") 2>&1

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC
export QWEN_CACHE_DIR LIBERO_WORKER_ENV_SOURCE WORKER_PYTHON_BIN PYTHON_BIN
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"

declare -A CKPTS=(
  [imagewam]="${IMAGEWAM_CKPT}"
  [geoeffect_2d]="${GEOEFFECT_2D_CKPT}"
  [geoeffect_2d3d]="${GEOEFFECT_2D3D_CKPT}"
)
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
  local arm="$1"
  local checkpoint="${CKPTS[${arm}]}"
  local run_id="${SCREEN_ID}-hard13-t25-49-${arm}"
  local result_dir
  result_dir="$(resolve_result_dir "${run_id}")"
  if is_complete "${result_dir}"; then
    echo "[libero-geoeffect-eval] reuse arm=${arm} dir=${result_dir}"
    RESULT_DIRS["${arm}"]="${result_dir}"
    return
  fi

  echo "[libero-geoeffect-eval] arm=${arm} checkpoint=${checkpoint}"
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
  ) 2>&1 | tee "${REPORT_DIR}/logs/eval_${arm}.log"

  result_dir="$(resolve_result_dir "${run_id}")"
  is_complete "${result_dir}" \
    || fail "arm=${arm} returned without a complete result: ${result_dir:-unresolved}"
  RESULT_DIRS["${arm}"]="${result_dir}"
  printf '%s\n' "${result_dir}" > "${REPORT_DIR}/${arm}_result_dir.txt"
}

echo "[libero-geoeffect-eval] screen=${SCREEN_ROOT}"
echo "[libero-geoeffect-eval] contract=plain-ImageWAM-inference/no-mask/no-teacher"
echo "[libero-geoeffect-eval] tasks=${EXPECTED_TASK_COUNT} trials=${TRIAL_START}..$((TRIAL_START + NUM_TRIALS - 1))"

run_arm imagewam
run_arm geoeffect_2d
run_arm geoeffect_2d3d

"${PYTHON_BIN}" scripts/analysis/compare_libero_geoeffect_screen.py \
  --imagewam-dir "${RESULT_DIRS[imagewam]}" \
  --geoeffect-2d-dir "${RESULT_DIRS[geoeffect_2d]}" \
  --geoeffect-2d3d-dir "${RESULT_DIRS[geoeffect_2d3d]}" \
  --expected-task-file "${TASK_FILE}" \
  --expected-trials "${NUM_TRIALS}" \
  --expected-trial-start "${TRIAL_START}" \
  --output-json "${REPORT_DIR}/comparison.json" \
  --output-md "${REPORT_DIR}/comparison.md"

cat > "${REPORT_DIR}/eval_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
screen_root=${SCREEN_ROOT}
imagewam_result=${RESULT_DIRS[imagewam]}
geoeffect_2d_result=${RESULT_DIRS[geoeffect_2d]}
geoeffect_2d3d_result=${RESULT_DIRS[geoeffect_2d3d]}
comparison=${REPORT_DIR}/comparison.json
EOF
echo "[libero-geoeffect-eval] complete report=${REPORT_DIR}/comparison.md"
