#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

ACTION="${1:-both}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
RUN_ROOT="${RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/full_state_alignment/libero}"

BASE_ID="${BASE_ID:-libero-imagewam-matched-s2500-seed42-r1}"
METHOD_ID="${METHOD_ID:-libero-full-state-align-s2500-lw0p02-seed42-r1}"
BASE_RUN="${RUN_ROOT}/${BASE_ID}"
METHOD_RUN="${RUN_ROOT}/${METHOD_ID}"
BASE_CKPT="${BASE_CKPT:-${BASE_RUN}/checkpoints/weights/step_002500.pt}"
METHOD_CKPT="${METHOD_CKPT:-${METHOD_RUN}/checkpoints/weights/step_002500.pt}"
BASE_STATS="${BASE_STATS:-${BASE_RUN}/dataset_stats.json}"
METHOD_STATS="${METHOD_STATS:-${METHOD_RUN}/dataset_stats.json}"

TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_geoeffect_historical_nonperfect13_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-13}"
NUM_TRIALS="${NUM_TRIALS:-25}"
TRIAL_START="${TRIAL_START:-25}"
NUM_GPUS="${NUM_GPUS:-8}"
EVAL_SEED="${EVAL_SEED:-42}"
PAIR_ID="${PAIR_ID:-libero-full-state-align-s2500-seed42-hard13-t25-49-r1}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_full_state_alignment_screen}"
REPORT_ROOT="${REPORT_ROOT:-${METHOD_RUN}/evaluation/hard13_t25_49}"
LAUNCH_ROOT="${EVAL_ROOT}/_launch"
BASE_EVAL_ID="${PAIR_ID}-imagewam"
METHOD_EVAL_ID="${PAIR_ID}-full-state-align"
BASE_POINTER="${LAUNCH_ROOT}/${BASE_EVAL_ID}/resolved_result_dir.txt"
METHOD_POINTER="${LAUNCH_ROOT}/${METHOD_EVAL_ID}/resolved_result_dir.txt"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"

fail() { echo "[full-state-eval:error] $*" >&2; exit 2; }
case "${ACTION}" in baseline|method|compare|both|preflight) ;; *) fail "bad action=${ACTION}" ;; esac
for value in "${EXPECTED_TASK_COUNT}" "${NUM_TRIALS}" "${TRIAL_START}" "${EVAL_SEED}"; do
  [[ "${value}" =~ ^[0-9]+$ ]] || fail "counts/seeds must be non-negative integers"
done
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in "${TASK_FILE}" "${METHOD_CKPT}" "${METHOD_STATS}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
if [[ "${ACTION}" == baseline || "${ACTION}" == compare || "${ACTION}" == both ]]; then
  for path in "${BASE_CKPT}" "${BASE_STATS}"; do
    [[ -s "${path}" ]] || fail "missing matched control: ${path}"
  done
fi
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] \
  || fail "task count=${task_count}, expected ${EXPECTED_TASK_COUNT}"
mkdir -p "${LAUNCH_ROOT}" "${REPORT_ROOT}"

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC QWEN_CACHE_DIR
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"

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
    echo "[full-state-eval] reuse arm=${arm} result=${existing}"
    return 0
  fi
  local fingerprint
  fingerprint="$(
    "${PYTHON_BIN}" scripts/analysis/target3d_eval_manifest.py \
      fingerprint "${ckpt}" --mode sampled --field id
  )"
  echo "[full-state-eval] arm=${arm} checkpoint=${ckpt} fingerprint=${fingerprint}"
  mkdir -p "$(dirname "${pointer}")"
  TASK=libero_flux2_klein_4b_base_imagewam \
  CKPT_PATH="${ckpt}" DATASET_STATS_PATH="${stats}" \
  NUM_GPUS="${NUM_GPUS}" MAX_TASKS_PER_GPU=1 CHUNK_SIZE=1 \
  NUM_TRIALS="${NUM_TRIALS}" \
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
    echo "[full-state-eval] preflight arm=${arm} complete"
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
  "${PYTHON_BIN}" scripts/analysis/target3d_eval_manifest.py inspect \
    --result-dir "${result_dir}" --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline \
    --expected-checkpoint-fingerprint "${fingerprint}" >/dev/null
  printf '%s\n' "${result_dir}" >"${pointer}"
  echo "[full-state-eval] completed arm=${arm} result=${result_dir}"
}

compare_pair() {
  local baseline method
  baseline="$(result_from_pointer "${BASE_POINTER}" || true)"
  method="$(result_from_pointer "${METHOD_POINTER}" || true)"
  [[ -n "${baseline}" ]] || fail "matched baseline result is incomplete"
  [[ -n "${method}" ]] || fail "FullStateAlign result is incomplete"
  PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" scripts/analysis/compare_libero_geoeffect_pair.py \
      --method-dir "${method}" --baseline-dir "${baseline}" \
      --expected-task-file "${TASK_FILE}" \
      --expected-trials "${NUM_TRIALS}" --expected-trial-start "${TRIAL_START}" \
      --output-json "${REPORT_ROOT}/comparison.json" \
      --output-md "${REPORT_ROOT}/comparison.md"
  echo "[full-state-eval] comparison=${REPORT_ROOT}/comparison.md"
}

echo "[full-state-eval] pair=${PAIR_ID}"
echo "[full-state-eval] contract=matched-2500/plain-ImageWAM-inference/no-auxiliary-at-inference"
echo "[full-state-eval] tasks=${EXPECTED_TASK_COUNT} trials=${TRIAL_START}..$((TRIAL_START + NUM_TRIALS - 1))"

if [[ "${ACTION}" == preflight ]]; then


  DRY_RUN=true run_arm method "${METHOD_CKPT}" "${METHOD_STATS}" \
    "${METHOD_EVAL_ID}-preflight" "${METHOD_POINTER}.preflight"
  echo "[full-state-eval] preflight passed; no rollout started"
  exit 0
fi

case "${ACTION}" in
  baseline)
    run_arm baseline "${BASE_CKPT}" "${BASE_STATS}" "${BASE_EVAL_ID}" "${BASE_POINTER}"
    ;;
  method)
    run_arm method "${METHOD_CKPT}" "${METHOD_STATS}" "${METHOD_EVAL_ID}" "${METHOD_POINTER}"
    ;;
  compare)
    compare_pair
    ;;
  both)
    run_arm baseline "${BASE_CKPT}" "${BASE_STATS}" "${BASE_EVAL_ID}" "${BASE_POINTER}"
    run_arm method "${METHOD_CKPT}" "${METHOD_STATS}" "${METHOD_EVAL_ID}" "${METHOD_POINTER}"
    compare_pair
    ;;
esac
