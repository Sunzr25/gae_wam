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

LIBERO_PLUS_DIR="${LIBERO_PLUS_DIR:-${REPO_ROOT}/third_party/LIBERO-plus}"
LIBERO_PLUS_PACKAGE="${LIBERO_PLUS_DIR}/libero/libero"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/configs/eval/libero_plus_runtime}"
CLASSIFICATION_FILE="${CLASSIFICATION_FILE:-${LIBERO_PLUS_PACKAGE}/benchmark/task_classification.json}"
PROTOCOL_ROOT="${PROTOCOL_ROOT:-${REPO_ROOT}/artifacts/libero_plus/protocol/full10030_v1}"
TASK_FILE="${TASK_FILE:-${PROTOCOL_ROOT}/tasks.list}"
PROTOCOL_JSON="${PROTOCOL_JSON:-${PROTOCOL_ROOT}/protocol.json}"

PAIR_ID="${PAIR_ID:-libero-plus-geoeffect-paper-e10-seed42-full10030-r1}"
EVAL_ACTION="${EVAL_ACTION:-both}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_plus_geoeffect_paper_matched_full10030}"
EXPECTED_TASK_COUNT=10030
NUM_TRIALS=1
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
REPORT_ROOT="${REPORT_ROOT:-${METHOD_ROOT}/evaluation/libero_plus_full10030}"

BASE_ID="${BASE_ID:-${PAIR_ID}-imagewam-release}"
METHOD_ID="${METHOD_ID:-${PAIR_ID}-geoeffect}"
LAUNCH_ROOT="${EVAL_ROOT}/_launch"
BASE_POINTER="${LAUNCH_ROOT}/${BASE_ID}/resolved_result_dir.txt"
METHOD_POINTER="${LAUNCH_ROOT}/${METHOD_ID}/resolved_result_dir.txt"

fail() { echo "[libero-plus-full:error] $*" >&2; exit 2; }
case "${EVAL_ACTION}" in baseline|method|compare|both) ;; *) fail "bad EVAL_ACTION=${EVAL_ACTION}" ;; esac
[[ "${EVAL_SEED}" =~ ^[0-9]+$ ]] || fail "EVAL_SEED must be a non-negative integer"
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in "${BASE_CKPT}" "${BASE_STATS}" "${CLASSIFICATION_FILE}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
for path in "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing model input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

if [[ "${PREFLIGHT_ONLY:-false}" != true ]]; then
  PYTHON_BIN="${PYTHON_BIN}" LIBERO_PLUS_DIR="${LIBERO_PLUS_DIR}" \
    LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH}" \
    bash "${REPO_ROOT}/scripts/setup/_install_libero_plus_env.sh"
fi

"${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/prepare_libero_plus_manifest.py" \
  --libero-plus-root "${LIBERO_PLUS_DIR}" \
  --task-file "${TASK_FILE}" --protocol-json "${PROTOCOL_JSON}" >/dev/null
task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] \
  || fail "task count=${task_count}, expected=${EXPECTED_TASK_COUNT}"
mkdir -p "${LAUNCH_ROOT}"

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC QWEN_CACHE_DIR
export LIBERO_CONFIG_PATH
export LIBERO_BENCHMARK_PROVIDER=libero
export PYTHONPATH="${LIBERO_PLUS_DIR}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export WORKER_PYTHONPATH="${PYTHONPATH}"
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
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
    echo "[libero-plus-full] reuse arm=${arm} result=${existing}"
    return 0
  fi
  echo "[libero-plus-full] run arm=${arm} checkpoint=${ckpt} tasks=${EXPECTED_TASK_COUNT}"
  local fingerprint
  fingerprint="$(
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/target3d_eval_manifest.py" \
      fingerprint "${ckpt}" --mode sampled --field id
  )"
  mkdir -p "$(dirname "${pointer}")"
  FLUX2_VARIANT=4b TASK=libero_flux2_klein_4b_base_imagewam \
  CKPT_PATH="${ckpt}" DATASET_STATS_PATH="${stats}" \
  TASK_SAMPLE_RATIO=1.0 QWEN_CONTEXT_LEN=512 \
  NUM_GPUS="${NUM_GPUS}" MAX_TASKS_PER_GPU=1 CHUNK_SIZE=20 NUM_TRIALS="${NUM_TRIALS}" \
    bash "${SCRIPT_DIR}/run_eval_flux2_libero_plus.sh" \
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
    echo "[libero-plus-full] preflight arm=${arm} complete"
    return 0
  fi
  local -a summaries=()
  mapfile -t summaries < <(
    find "${EVAL_ROOT}" -mindepth 2 -maxdepth 5 -type f \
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
  echo "[libero-plus-full] completed arm=${arm} result=${result_dir}"
}

compare_pair() {
  local baseline method
  baseline="$(result_from_pointer "${BASE_POINTER}" || true)"
  method="$(result_from_pointer "${METHOD_POINTER}" || true)"
  [[ -n "${baseline}" ]] || fail "baseline result is incomplete"
  [[ -n "${method}" ]] || fail "method result is incomplete"
  mkdir -p "${REPORT_ROOT}"
  PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_plus_geoeffect_pair.py" \
      --method-dir "${method}" --baseline-dir "${baseline}" \
      --expected-task-file "${TASK_FILE}" \
      --classification-file "${CLASSIFICATION_FILE}" \
      --expected-trials "${NUM_TRIALS}" --expected-trial-start "${TRIAL_START}" \
      --method-label "${METHOD_LABEL:-GeoEffect}" --baseline-label "${BASELINE_LABEL:-ImageWAM}" \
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
