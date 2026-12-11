#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"

PAIR_ID="${PAIR_ID:-libero-geoeffect-paper-e10-seed42-full40-t0-24-r1}"
EVAL_ACTION="${EVAL_ACTION:-method}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_all_40_tasks.list}"
EXPECTED_TASK_COUNT=40
NUM_TRIALS=25
TRIAL_START=0
NUM_GPUS="${NUM_GPUS:-8}"
EVAL_SEED="${EVAL_SEED:-42}"

BASE_ROOT="${BASE_ROOT:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b}"
BASE_CKPT="${BASE_CKPT:-${BASE_ROOT}/model.pt}"
BASE_STATS="${BASE_STATS:-${BASE_ROOT}/dataset_stats.json}"
METHOD_RUN_ID="${METHOD_RUN_ID:-libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1}"
METHOD_ROOT="${METHOD_ROOT:-${RUNS_ROOT}/${METHOD_RUN_ID}}"
METHOD_CKPT="${METHOD_CKPT:-${METHOD_ROOT}/checkpoints/weights/step_034720.pt}"
METHOD_STATS="${METHOD_STATS:-${METHOD_ROOT}/dataset_stats.json}"
REPORT_ROOT="${REPORT_ROOT:-${METHOD_ROOT}/evaluation/full40_t0_24}"

BASE_ID="${BASE_ID:-${PAIR_ID}-imagewam-release}"
METHOD_ID="${METHOD_ID:-${PAIR_ID}-geoeffect}"
LAUNCH_ROOT="${EVAL_ROOT}/_launch"
BASE_POINTER="${LAUNCH_ROOT}/${BASE_ID}/resolved_result_dir.txt"
METHOD_POINTER="${LAUNCH_ROOT}/${METHOD_ID}/resolved_result_dir.txt"

fail() { echo "[paper-full40:error] $*" >&2; exit 2; }
case "${EVAL_ACTION}" in baseline|method|compare|both) ;; *) fail "bad EVAL_ACTION=${EVAL_ACTION}" ;; esac
[[ "${EVAL_SEED}" =~ ^[0-9]+$ ]] || fail "EVAL_SEED must be a non-negative integer"
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in "${TASK_FILE}" "${BASE_CKPT}" "${BASE_STATS}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
for path in "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing model input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] || fail "task count=${task_count}, expected 40"
mkdir -p "${LAUNCH_ROOT}"

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC QWEN_CACHE_DIR
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
if [[ "${PREFLIGHT_ONLY:-false}" == true ]]; then
  export DRY_RUN=true
fi

result_from_pointer() {
  local pointer="$1"
  [[ -s "${pointer}" ]] || return 1
  local result
  result="$(head -n 1 "${pointer}")"
  [[ -s "${result}/summary.json" ]] || return 1
  printf '%s\n' "${result}"
}

run_arm() {
  local arm="$1" ckpt="$2" stats="$3" eval_id="$4" pointer="$5"
  local existing=""
  existing="$(result_from_pointer "${pointer}" || true)"
  if [[ -n "${existing}" ]]; then
    echo "[paper-full40] reuse arm=${arm} result=${existing}"
    return 0
  fi
  echo "[paper-full40] run arm=${arm} checkpoint=${ckpt}"
  local fingerprint
  fingerprint="$(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py" \
      fingerprint "${ckpt}" --mode sampled --field id
  )"
  mkdir -p "$(dirname "${pointer}")"
  TASK=libero_flux2_klein_4b_base_imagewam \
  CKPT_PATH="${ckpt}" DATASET_STATS_PATH="${stats}" \
  NUM_GPUS="${NUM_GPUS}" MAX_TASKS_PER_GPU=1 CHUNK_SIZE=1 NUM_TRIALS="${NUM_TRIALS}" \
    bash "${SCRIPT_DIR}/run_eval_flux2_libero.sh" \
      EVALUATION.output_dir="${EVAL_ROOT}/${eval_id}" \
      EVALUATION.trial_start="${TRIAL_START}" \
      EVALUATION.mask_provider=none \
      EVALUATION.save_rollout_video=false \
      EVALUATION.visualize_future_video=false \
      ++EVALUATION.action_mode=baseline \
      ++EVALUATION.checkpoint_fingerprint="${fingerprint}" \
      MULTIRUN.task_file="${TASK_FILE}" \
      seed="${EVAL_SEED}"
  if [[ "${DRY_RUN:-false}" == true ]]; then
    echo "[paper-full40] preflight arm=${arm} complete"
    return 0
  fi
  local -a summaries=()
  mapfile -t summaries < <(
    find "${EVAL_ROOT}" -mindepth 2 -maxdepth 4 -type f \
      -path "*/${eval_id}/summary.json" -size +0c -print
  )
  [[ "${#summaries[@]}" -eq 1 ]] \
    || fail "expected one summary for ${eval_id}, found ${#summaries[@]}"
  local result_dir
  result_dir="$(dirname "${summaries[0]}")"
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py" inspect \
    --result-dir "${result_dir}" --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline \
    --expected-checkpoint-fingerprint "${fingerprint}" >/dev/null
  printf '%s\n' "${result_dir}" >"${pointer}"
  echo "[paper-full40] completed arm=${arm} result=${result_dir}"
}

compare_pair() {
  local baseline method
  baseline="$(result_from_pointer "${BASE_POINTER}" || true)"
  method="$(result_from_pointer "${METHOD_POINTER}" || true)"
  [[ -n "${baseline}" ]] || fail "baseline result is incomplete: run EVAL_ACTION=baseline first"
  [[ -n "${method}" ]] || fail "method result is incomplete"
  mkdir -p "${REPORT_ROOT}"
  PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_geoeffect_pair.py" \
      --method-dir "${method}" --baseline-dir "${baseline}" \
      --expected-task-file "${TASK_FILE}" \
      --expected-trials "${NUM_TRIALS}" --expected-trial-start "${TRIAL_START}" \
      --output-json "${REPORT_ROOT}/comparison.json" \
      --output-md "${REPORT_ROOT}/comparison.md"
}

case "${EVAL_ACTION}" in
  baseline)
    run_arm baseline "${BASE_CKPT}" "${BASE_STATS}" "${BASE_ID}" "${BASE_POINTER}"
    ;;
  method)
    [[ -s "${METHOD_CKPT}" ]] || fail "method checkpoint is not ready: ${METHOD_CKPT}"
    [[ -s "${METHOD_STATS}" ]] || fail "method stats are not ready: ${METHOD_STATS}"
    run_arm method "${METHOD_CKPT}" "${METHOD_STATS}" "${METHOD_ID}" "${METHOD_POINTER}"
    if result_from_pointer "${BASE_POINTER}" >/dev/null; then
      compare_pair
    else
      echo "[paper-full40] method evaluation complete; exact-paired baseline deferred"
      echo "[paper-full40] screening reference=historical paper-matched ImageWAM 974/1000 (97.4%)"
    fi
    ;;
  compare)
    compare_pair
    ;;
  both)
    run_arm baseline "${BASE_CKPT}" "${BASE_STATS}" "${BASE_ID}" "${BASE_POINTER}"
    [[ -s "${METHOD_CKPT}" ]] || fail "method checkpoint is not ready: ${METHOD_CKPT}"
    [[ -s "${METHOD_STATS}" ]] || fail "method stats are not ready: ${METHOD_STATS}"
    run_arm method "${METHOD_CKPT}" "${METHOD_STATS}" "${METHOD_ID}" "${METHOD_POINTER}"
    if [[ "${DRY_RUN:-false}" != true ]]; then
      compare_pair
    fi
    ;;
esac
