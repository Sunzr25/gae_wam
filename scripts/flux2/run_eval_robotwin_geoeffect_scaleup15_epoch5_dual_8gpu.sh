#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[scaleup15-dual-eval:error] NUM_GPUS must be 8" >&2
  exit 2
}

RUN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
IMAGE_RUN="${RUN_ROOT}/imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"
STEP_TAG="step_002345"

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
FLUX2_QWEN3_MODEL_SPEC="/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

CLEAN_SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/protocol_prep/clean_seed_manifest/robotwin_expert_eval_seeds_v1.json"
RANDOM_SEED_MANIFEST="${ROBOTWIN_DUAL_RANDOM_SEED_MANIFEST:-${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_v1/robotwin_expert_eval_seeds_v1.json}"
EVAL_PHASES="${ROBOTWIN_DUAL_EVAL_PHASES:-clean,random}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_scaleup15_resolved_v2_robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_v1"
EPISODES=20
SEED=42

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"

fail() {
  echo "[scaleup15-dual-eval:error] $*" >&2
  exit 2
}

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
for path in \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${GEOEFFECT_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${DATASET_STATS}" "${CLEAN_SEED_MANIFEST}" "${RANDOM_SEED_MANIFEST}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source"

mkdir -p "${EVAL_ROOT}/logs" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.scaleup15-dual-eval.lock"
flock -n "${LOCK_FD}" || fail "another dual evaluation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${EVAL_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

eval_complete() {
  local output_dir="$1"
  local phase="$2"
  [[ -s "${output_dir}/summary.json" && ! -s "${output_dir}/failed_tasks.txt" ]] || return 1
  local task states
  for task in "${TASKS[@]}"; do
    states="${output_dir}/${task}/episode_end_states.jsonl"
    [[ -s "${states}" && "$(wc -l <"${states}")" -eq "${EPISODES}" ]] || return 1
  done
  "${PYTHON_BIN}" - "${output_dir}/summary.json" "${phase}" <<'PY'
import json
import sys

value = json.load(open(sys.argv[1]))
assert value["phases"] == [sys.argv[2]]
assert len(value["per_task"]) == 15
PY
}

run_arm() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local phase="$4"
  local gpu_ids="$5"
  local seed_manifest="$6"
  shift 6
  local output_name="closed_loop_${label}_${phase}_epoch5_v1"
  local output_dir="${RESULT_ROOT}/${output_name}"
  local log="${EVAL_ROOT}/logs/${output_name}.log"

  if eval_complete "${output_dir}" "${phase}"; then
    echo "[scaleup15-dual-eval] reuse arm=${label} phase=${phase}"
    return 0
  fi
  [[ ! -e "${output_dir}" ]] \
    || fail "partial output exists; inspect or move it before retry: ${output_dir}"

  env \
    TASK="${task_config}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=4 MAX_TASKS_PER_GPU=1 PHASES="[${phase}]" \
    EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_ids}" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_ROOT}/${output_name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${seed_manifest}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" "$@" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  eval_complete "${output_dir}" "${phase}" \
    || fail "incomplete arm=${label} phase=${phase}; inspect ${log}"
}

run_phase() {
  local phase="$1"
  local seed_manifest="$2"
  echo "[scaleup15-dual-eval] phase=${phase}; 300 exact episodes per arm"
  run_arm imagewam robotwin_flux2_klein_4b_matched_clean_imagewam \
    "${IMAGE_RUN}" "${phase}" \
    "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]}]" \
    "${seed_manifest}" &
  local image_pid=$!
  run_arm geoeffect_imagewam robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam \
    "${GEOEFFECT_RUN}" "${phase}" \
    "[${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
    "${seed_manifest}" "model.geometric_effect.enabled=false" &
  local geoeffect_pid=$!

  local failed=0
  wait "${image_pid}" || failed=1
  wait "${geoeffect_pid}" || failed=1
  (( failed == 0 )) || fail "one or more ${phase} arms failed"
}

case ",${EVAL_PHASES}," in
  *,clean,*) run_phase clean "${CLEAN_SEED_MANIFEST}" ;;
esac
case ",${EVAL_PHASES}," in
  *,random,*) run_phase random "${RANDOM_SEED_MANIFEST}" ;;
esac
[[ ",${EVAL_PHASES}," == *,clean,* || ",${EVAL_PHASES}," == *,random,* ]] \
  || fail "ROBOTWIN_DUAL_EVAL_PHASES must contain clean and/or random"

echo "[scaleup15-dual-eval:done] results=${RESULT_ROOT}"
