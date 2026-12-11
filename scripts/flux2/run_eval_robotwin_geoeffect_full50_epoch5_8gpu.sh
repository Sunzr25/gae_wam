#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
ARM="${ROBOTWIN_FULL50_ARM:-geoeffect_imagewam}"
INITIALIZATION="${ROBOTWIN_FULL50_INITIALIZATION:-release_adaptation}"
PHASE_SELECTION="${ROBOTWIN_FULL50_EVAL_PHASES:-both}"
EPISODES=100

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_MODEL="/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B"
SEED_ROOT="${ROBOTWIN_FULL50_SEED_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/full50_eval_seeds_v1}"

fail() {
  echo "[robotwin-full50-eval:error] $*" >&2
  exit 2
}

case "${ARM}" in imagewam|mask_imagewam|geoeffect_imagewam) ;; *) fail "invalid ROBOTWIN_FULL50_ARM=${ARM}" ;; esac
case "${INITIALIZATION}" in release_adaptation|foundation_matched) ;; *) fail "invalid initialization=${INITIALIZATION}" ;; esac
case "${PHASE_SELECTION}" in clean|random|both) ;; *) fail "ROBOTWIN_FULL50_EVAL_PHASES must be clean, random, or both" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "full-50 evaluation requires exactly eight GPUs"

if [[ "${INITIALIZATION}" == "release_adaptation" ]]; then
  RUN_ID="robotwin-geoeffect-full50-release-epoch5-seed42-r1"
  OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_full50_release"
  STEP=6440
else
  RUN_ID="robotwin-geoeffect-full50-foundation-epoch5-seed42-r1"
  OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_full50_foundation"
  STEP=7100
fi
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
RUN_DIR="${RUN_ROOT}/${ARM}"
STEP_TAG="$(printf 'step_%06d' "${STEP}")"
CKPT_PATH="${RUN_DIR}/checkpoints/weights/${STEP_TAG}.pt"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_100_v1"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/$(basename "${OUTPUT_ROOT}")_${RUN_ID}"
mkdir -p "${EVAL_ROOT}/logs" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_DIR}/.full50-eval.lock"
flock -n "${LOCK_FD}" || fail "another evaluation is active for ${ARM}/${INITIALIZATION}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
REQUIRED_INPUTS=("${CKPT_PATH}" "${DATASET_STATS}")
if [[ "${PHASE_SELECTION}" != "random" ]]; then
  REQUIRED_INPUTS+=("${SEED_ROOT}/clean/robotwin_expert_eval_seeds_v1.json")
fi
if [[ "${PHASE_SELECTION}" != "clean" ]]; then
  REQUIRED_INPUTS+=("${SEED_ROOT}/random/robotwin_expert_eval_seeds_v1.json")
fi
for path in "${REQUIRED_INPUTS[@]}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

case "${ARM}" in
  imagewam) TASK_CONFIG=robotwin_flux2_klein_4b_matched_clean_imagewam ;;
  mask_imagewam) TASK_CONFIG=robotwin_flux2_klein_4b_mask_clean_imagewam ;;
  geoeffect_imagewam) TASK_CONFIG=robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam ;;
esac

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

eval_complete() {
  local output_dir="$1"
  local phase="$2"
  [[ -s "${output_dir}/summary.json" && ! -s "${output_dir}/failed_tasks.txt" ]] || return 1
  local count
  count="$(find "${output_dir}" -mindepth 2 -maxdepth 2 -type f -name episode_end_states.jsonl -exec sh -c '[ "$(wc -l < "$1")" -eq 100 ] && echo 1' _ {} \; | wc -l)"
  [[ "${count}" -eq 50 ]] || return 1
  "${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}" - "${output_dir}/summary.json" "${phase}" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
assert d["phases"] == [sys.argv[2]]
assert len(d["per_task"]) == 50
assert d["contract"]["eval_num_episodes"] == 100
PY
}

run_phase() {
  local phase="$1"
  local manifest="${SEED_ROOT}/${phase}/robotwin_expert_eval_seeds_v1.json"
  local output_name="closed_loop_${ARM}_${phase}_epoch5_100_v1"
  local output_dir="${RESULT_ROOT}/${output_name}"
  local log="${EVAL_ROOT}/logs/${output_name}.log"
  if eval_complete "${output_dir}" "${phase}"; then
    echo "[robotwin-full50-eval] reuse arm=${ARM} phase=${phase}"
    return 0
  fi
  [[ ! -e "${output_dir}" ]] || fail "partial evaluation exists; preserve and inspect before retry: ${output_dir}"

  local -a extra=(
    "EVALUATION.output_dir=${EVAL_ROOT}/${output_name}"
    "EVALUATION.num_inference_steps=10"
    "EVALUATION.eval_seed_manifest=${manifest}"
    "EVALUATION.target3d_runtime.log_diagnostics=false"
    "seed=42"
    "++data.train.processor.mask_sidecar_dir=null"
    "++data.train.processor.mask_required=false"
    "++data.train.processor.geometry_sidecar_dir=null"
    "++data.train.processor.geometry_required=false"
  )
  if [[ "${ARM}" == "geoeffect_imagewam" ]]; then
    extra+=("model.geometric_effect.enabled=false")
  fi
  env TASK="${TASK_CONFIG}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${CKPT_PATH}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${QWEN_MODEL}" \
    NUM_GPUS=8 MAX_TASKS_PER_GPU=2 PHASES="[${phase}]" \
    EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh "${extra[@]}" >"${log}" 2>&1
  eval_complete "${output_dir}" "${phase}" \
    || fail "incomplete arm=${ARM} phase=${phase}; inspect ${log}"
}

if [[ "${PHASE_SELECTION}" != "random" ]]; then run_phase clean; fi
if [[ "${PHASE_SELECTION}" != "clean" ]]; then run_phase random; fi
echo "[robotwin-full50-eval:done] arm=${ARM} initialization=${INITIALIZATION} results=${RESULT_ROOT}"
