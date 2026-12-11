#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[nomask-100ep-eval:error] exactly eight GPUs are required" >&2
  exit 2
}

RUN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
IMAGE_RUN="${RUN_ROOT}/imagewam"
NOMASK_GEO_RUN="${RUN_ROOT}/geoeffect_nomask_imagewam"
STEP_TAG="step_002345"

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_MODEL="/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
VULKAN_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

CLEAN_MANIFEST="${RUN_ROOT}/frozen_seed_manifests_100ep_v1/clean/robotwin_expert_eval_seeds_v1.json"


RANDOM_MANIFEST="${RUN_ROOT}/frozen_seed_manifests_100ep_v2/random/robotwin_expert_eval_seeds_v1.json"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_scaleup15_resolved_v2_robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_100ep_v1"
REPORT_JSON="${RUN_ROOT}/nomask_continuation_dual_clean_random_100ep_comparison.json"
REPORT_MD="${RUN_ROOT}/nomask_continuation_dual_clean_random_100ep_comparison.md"
WARP_CACHE_ROOT="${ROBOTWIN_EVAL_WARP_CACHE_ROOT:-/tmp/imagewam-warp-cache-nomask-100ep-v1}"
EPISODES=100
SEED=42

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"

fail() {
  echo "[nomask-100ep-eval:error] $*" >&2
  exit 2
}

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
for path in \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${NOMASK_GEO_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${DATASET_STATS}" "${CLEAN_MANIFEST}" "${RANDOM_MANIFEST}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source"

mkdir -p \
  "${EVAL_ROOT}/logs" "${RESULT_ROOT}" "${RUN_ROOT}/failed_attempts" \
  "${WARP_CACHE_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.nomask-100ep-dual-eval.lock"
flock -n "${LOCK_FD}" || fail "another mask-free 100-episode evaluation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true


export IMAGEWAM_WARP_CACHE_ROOT="${WARP_CACHE_ROOT}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_DIR="${VULKAN_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_DIR}/manifest.json" ]]; then
  export LD_LIBRARY_PATH="${VULKAN_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  SHIM_DIR="${EVAL_ROOT}/runtime/bin"
  mkdir -p "${SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

eval_complete() {
  local output_dir="$1"
  local phase="$2"
  local expected_checkpoint="$3"
  local expected_manifest="$4"
  [[ -s "${output_dir}/summary.json" && ! -s "${output_dir}/failed_tasks.txt" ]] || return 1
  local task states
  for task in "${TASKS[@]}"; do
    states="${output_dir}/${task}/episode_end_states.jsonl"
    [[ -s "${states}" && "$(wc -l <"${states}")" -eq "${EPISODES}" ]] || return 1
  done
  "${PYTHON_BIN}" - \
    "${output_dir}/summary.json" "${phase}" "${expected_checkpoint}" "${expected_manifest}" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
contract = value["contract"]
assert value["phases"] == [sys.argv[2]]
assert len(value["per_task"]) == 15
assert int(contract["eval_num_episodes"]) == 100
assert Path(contract["checkpoint"]).resolve() == Path(sys.argv[3]).resolve()
assert Path(contract["eval_seed_manifest"]).resolve() == Path(sys.argv[4]).resolve()
PY
}

run_arm() {
  local label="$1"
  local task_config="$2"
  local checkpoint="$3"
  local phase="$4"
  local gpu_ids="$5"
  local manifest="$6"
  local num_gpus="$7"
  shift 7

  local name="closed_loop_${label}_${phase}_epoch5_100ep_v1"
  local output="${RESULT_ROOT}/${name}"
  local log="${EVAL_ROOT}/logs/${name}.log"
  if eval_complete "${output}" "${phase}" "${checkpoint}" "${manifest}"; then
    echo "[nomask-100ep-eval] reuse arm=${label} phase=${phase}"
    return 0
  fi
  if [[ -e "${output}" ]]; then
    local archive="${RUN_ROOT}/failed_attempts/${name}_$(date -u +%Y%m%dT%H%M%SZ)"
    mv "${output}" "${archive}"
    echo "[nomask-100ep-eval] archived partial output=${archive}"
  fi

  env \
    TASK="${task_config}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${checkpoint}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${QWEN_MODEL}" \
    NUM_GPUS="${num_gpus}" MAX_TASKS_PER_GPU=1 PHASES="[${phase}]" \
    EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_ids}" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_ROOT}/${name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${manifest}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" "$@" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  eval_complete "${output}" "${phase}" "${checkpoint}" "${manifest}" \
    || fail "incomplete arm=${label} phase=${phase}; inspect ${log}"
}

run_phase() {
  local phase="$1"
  local manifest="$2"
  local image_checkpoint="${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt"
  local geo_checkpoint="${NOMASK_GEO_RUN}/checkpoints/weights/${STEP_TAG}.pt"
  local image_output="${RESULT_ROOT}/closed_loop_imagewam_${phase}_epoch5_100ep_v1"
  local geo_output="${RESULT_ROOT}/closed_loop_geoeffect_nomask_imagewam_${phase}_epoch5_100ep_v1"
  local image_done=false
  local geo_done=false
  if eval_complete "${image_output}" "${phase}" "${image_checkpoint}" "${manifest}"; then
    image_done=true
  fi
  if eval_complete "${geo_output}" "${phase}" "${geo_checkpoint}" "${manifest}"; then
    geo_done=true
  fi

  if [[ "${image_done}" == true && "${geo_done}" == true ]]; then
    echo "[nomask-100ep-eval] reuse both arms phase=${phase}"
    return 0
  fi

  echo "[nomask-100ep-eval] phase=${phase}; 1500 paired episodes per arm"

  # On a repair run, give all eight GPUs to the only missing arm instead of
  # leaving half the allocation idle while recomputing nothing.
  if [[ "${image_done}" == true ]]; then
    echo "[nomask-100ep-eval] reuse imagewam phase=${phase}; repair geoeffect on 8 GPUs"
    run_arm geoeffect_nomask_imagewam \
      robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
      "${geo_checkpoint}" "${phase}" \
      "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]},${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
      "${manifest}" 8 "model.geometric_effect.enabled=false"
    return 0
  fi
  if [[ "${geo_done}" == true ]]; then
    echo "[nomask-100ep-eval] reuse geoeffect phase=${phase}; repair imagewam on 8 GPUs"
    run_arm imagewam robotwin_flux2_klein_4b_matched_clean_imagewam \
      "${image_checkpoint}" "${phase}" \
      "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]},${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
      "${manifest}" 8
    return 0
  fi

  run_arm imagewam robotwin_flux2_klein_4b_matched_clean_imagewam \
    "${image_checkpoint}" "${phase}" \
    "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]}]" \
    "${manifest}" 4 &
  local image_pid=$!
  run_arm geoeffect_nomask_imagewam \
    robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
    "${geo_checkpoint}" "${phase}" \
    "[${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
    "${manifest}" 4 "model.geometric_effect.enabled=false" &
  local geo_pid=$!

  local failed=0
  wait "${image_pid}" || failed=1
  wait "${geo_pid}" || failed=1
  (( failed == 0 )) || fail "one or more ${phase} arms failed"
}

run_phase clean "${CLEAN_MANIFEST}"
run_phase random "${RANDOM_MANIFEST}"

"${PYTHON_BIN}" scripts/analysis/summarize_robotwin_dual_eval_detailed.py \
  --image-clean "${RESULT_ROOT}/closed_loop_imagewam_clean_epoch5_100ep_v1/summary.json" \
  --geoeffect-clean "${RESULT_ROOT}/closed_loop_geoeffect_nomask_imagewam_clean_epoch5_100ep_v1/summary.json" \
  --image-random "${RESULT_ROOT}/closed_loop_imagewam_random_epoch5_100ep_v1/summary.json" \
  --geoeffect-random "${RESULT_ROOT}/closed_loop_geoeffect_nomask_imagewam_random_epoch5_100ep_v1/summary.json" \
  --output-json "${REPORT_JSON}" --output-md "${REPORT_MD}" \
  >"${EVAL_ROOT}/logs/nomask_continuation_dual_100ep_comparison.log" 2>&1

echo "[nomask-100ep-eval:done] report=${REPORT_MD}"
