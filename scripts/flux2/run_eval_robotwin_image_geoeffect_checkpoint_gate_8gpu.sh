#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
RUN_ID="${ROBOTWIN_DUAL_RUN_ID:-robotwin-geoeffect-threeway-s30000-seed42-r1}"
OUTPUT_ROOT="${ROBOTWIN_DUAL_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
PROTOCOL="${ROBOTWIN_DUAL_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_threeway_checkpoint2500_v1.json}"
CHECKPOINT_STEP="${ROBOTWIN_DUAL_CHECKPOINT_STEP:-2500}"
STEP_TAG="$(printf 'step_%06d' "${CHECKPOINT_STEP}")"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_DUAL_DATASET_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
MASK_ROOT="${ROBOTWIN_DUAL_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${ROBOTWIN_DUAL_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ENDPOINT_SAMPLES="${ROBOTWIN_DUAL_ENDPOINT_SAMPLES:-128}"
EVAL_INFERENCE_STEPS="${ROBOTWIN_DUAL_EVAL_INFERENCE_STEPS:-10}"
CLOSED_LOOP_EPISODES="${ROBOTWIN_DUAL_CLOSED_LOOP_EPISODES:-20}"
IMAGE_RUN="${RUN_ROOT}/imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_long_${RUN_ID}"

fail() {
  echo "[robotwin-dual-gate:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "dual checkpoint evaluation requires eight GPUs"
[[ "${CHECKPOINT_STEP}" -eq 2500 ]] || fail "the checkpoint gate is fixed at step 2500"
[[ "${ENDPOINT_SAMPLES}" -eq 128 ]] || fail "endpoint contract fixes 128 samples"
[[ "${CLOSED_LOOP_EPISODES}" -eq 20 ]] || fail "closed-loop contract fixes 20 episodes per task"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" \
  "${DATASET_ROOT}/meta/info.json" \
  "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" \
  "${DATASET_STATS}" \
  "${IMAGE_RUN}/config.yaml" \
  "${GEOEFFECT_RUN}/config.yaml" \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${GEOEFFECT_RUN}/checkpoints/weights/${STEP_TAG}.pt"; do
  [[ -s "${path}" ]] || fail "missing dual-gate input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

mkdir -p "${RUN_ROOT}/logs" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.dual-checkpoint-eval.lock"
flock -n "${LOCK_FD}" || fail "another dual checkpoint evaluation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_image_dual_contract.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${IMAGE_RUN}/config.yaml" \
  --geoeffect "${GEOEFFECT_RUN}/config.yaml" \
  --output "${RUN_ROOT}/image_geoeffect_checkpoint2500_contract.json" \
  >"${RUN_ROOT}/logs/image_geoeffect_checkpoint2500_contract.log"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "evaluation requires eight visible GPUs"

run_endpoint() {
  local label="$1"
  local run_dir="$2"
  local gpu_id="$3"
  local report="${run_dir}/editing_audit/none.json"
  local log="${RUN_ROOT}/logs/endpoint_${label}_none.log"
  mkdir -p "${run_dir}/editing_audit"
  if [[ -s "${report}" ]]; then
    echo "[robotwin-dual-gate] reuse endpoint ${label}: ${report}"
    return 0
  fi
  env \
    -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT \
    -u TORCHELASTIC_RUN_ID -u TORCHELASTIC_RESTART_COUNT \
    -u TORCHELASTIC_MAX_RESTARTS -u TORCHELASTIC_ERROR_FILE \
    -u PMI_RANK -u PMI_SIZE -u PMI_LOCAL_RANK \
    -u OMPI_COMM_WORLD_RANK -u OMPI_COMM_WORLD_SIZE \
    -u OMPI_COMM_WORLD_LOCAL_RANK -u OMPI_COMM_WORLD_LOCAL_SIZE \
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    "${PYTHON_BIN}" scripts/analysis/evaluate_mask_imagewam_endpoint.py \
      --config "${run_dir}/config.yaml" \
      --checkpoint "${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
      --output "${report}" \
      --dataset-stats "${DATASET_STATS}" \
      --mask-sidecar-dir "${MASK_ROOT}" \
      --geometry-sidecar-dir "${GEOMETRY_ROOT}" \
      --mask-provider none \
      --calibrated-geometry required \
      --geometry-eligible-samples "${ENDPOINT_SAMPLES}" \
      --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
      --seed 42 \
      --device cuda:0 \
      --visualization-dir "${run_dir}/editing_audit/none_visualizations" \
      >"${log}" 2>&1
}

run_endpoint imagewam "${IMAGE_RUN}" "${GPU_IDS[0]}" & ep0=$!
run_endpoint geoeffect_imagewam "${GEOEFFECT_RUN}" "${GPU_IDS[1]}" & ep1=$!
endpoint_failed=0
for pid in "${ep0}" "${ep1}"; do
  if ! wait "${pid}"; then endpoint_failed=1; fi
done
(( endpoint_failed == 0 )) || fail "one or more dual endpoint audits failed"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${RUN_ROOT}/logs/dual_vulkan_runtime.json"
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
  FFMPEG_SHIM_DIR="${RUN_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
    --require collection \
    --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
    --robotwin-python "${PYTHON_BIN}" \
    --output-json "${RUN_ROOT}/dual_closed_loop_preflight.json" \
    >"${RUN_ROOT}/logs/dual_closed_loop_preflight.log"

CLOSED_LOOP_TASKS="adjust_bottle,beat_block_hammer,handover_block,open_microwave,scan_object"
run_closed_loop() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local gpu_ids="$4"
  local summary="${RESULT_ROOT}/closed_loop_${label}/summary.json"
  local log="${RUN_ROOT}/logs/closed_loop_${label}.log"
  local -a method_overrides=()
  if [[ "${label}" == "geoeffect_imagewam" ]]; then
    method_overrides+=("model.geometric_effect.enabled=false")
  fi
  if [[ -s "${summary}" ]]; then
    echo "[robotwin-dual-gate] reuse closed loop ${label}: ${summary}"
    return 0
  fi
  env \
    TASK="${task_config}" \
    USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=4 \
    MAX_TASKS_PER_GPU=1 \
    PHASES='[clean]' \
    EVAL_NUM_EPISODES="${CLOSED_LOOP_EPISODES}" \
    ACTION_HORIZON=16 \
    REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_ids}" \
      "EVALUATION.task_name='${CLOSED_LOOP_TASKS}'" \
      "EVALUATION.output_dir=${RUN_ROOT}/closed_loop_${label}" \
      "EVALUATION.num_inference_steps=${EVAL_INFERENCE_STEPS}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=42" \
      "${method_overrides[@]}" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  [[ -s "${summary}" ]] || fail "closed loop returned without ${summary}"
}

run_closed_loop imagewam \
  robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}" \
  "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]}]" & cl0=$!
run_closed_loop geoeffect_imagewam \
  robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
  "[${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" & cl1=$!
closed_loop_failed=0
for pid in "${cl0}" "${cl1}"; do
  if ! wait "${pid}"; then closed_loop_failed=1; fi
done
(( closed_loop_failed == 0 )) || fail "one or more dual closed-loop evaluations failed"

COMPARISON="${RUN_ROOT}/imagewam_vs_geoeffect_checkpoint2500_comparison.json"
"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_image_dual.py \
  --protocol "${PROTOCOL}" \
  --imagewam-endpoint "${IMAGE_RUN}/editing_audit/none.json" \
  --geoeffect-endpoint "${GEOEFFECT_RUN}/editing_audit/none.json" \
  --imagewam-summary "${RESULT_ROOT}/closed_loop_imagewam/summary.json" \
  --geoeffect-summary "${RESULT_ROOT}/closed_loop_geoeffect_imagewam/summary.json" \
  --output "${COMPARISON}" \
  >"${RUN_ROOT}/logs/imagewam_vs_geoeffect_checkpoint2500_comparison.log"

echo "[robotwin-dual-gate:done] comparison=${COMPARISON}"
echo "[robotwin-dual-gate:done] Mask-ImageWAM was not started; allocation remains owned by gpu_queue worker"
