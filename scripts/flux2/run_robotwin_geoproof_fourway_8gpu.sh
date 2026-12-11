#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
STEPS="${STEPS:-500}"
SEED="${SEED:-42}"
MODE="${GEOPROOF_MODE:-train_and_audit}"
CLOSED_LOOP="${GEOPROOF_CLOSED_LOOP:-true}"
REQUIRE_EXISTING_IMAGEWAM="${GEOPROOF_REQUIRE_EXISTING_IMAGEWAM:-false}"
RUN_ID="${GEOPROOF_RUN_ID:-robotwin-geoproof-fourway-s500-seed42-r1}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
MASK_ROOT="${GEOPROOF_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${GEOPROOF_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
PROTOCOL="${GEOPROOF_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoproof_fourway_v1.json}"
OUTPUT_ROOT="${GEOPROOF_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoproof}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
QWEN_PROMPT_MANIFEST="${QWEN_PROMPT_MANIFEST:-${PREP_ROOT}/qwen_prompts_clean_len512.json}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
LEROBOT_COMMIT="${LEROBOT_COMMIT:-8fff0fde7c79f23a93d845d1a50e985de01f8b8a}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ZERO_STAGE="${ZERO_STAGE:-1}"
EVAL_SAMPLES="${EVAL_SAMPLES:-32}"
EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"
CLOSED_LOOP_EPISODES="${GEOPROOF_CLOSED_LOOP_EPISODES:-5}"
MIN_FREE_GIB="${MIN_FREE_GIB:-80}"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"

fail() {
  echo "[robotwin-geoproof:error] $*" >&2
  exit 2
}

case "${MODE}" in
  train_and_audit|audit_only) ;;
  *) fail "GEOPROOF_MODE must be train_and_audit or audit_only" ;;
esac
case "${CLOSED_LOOP}" in
  true|false) ;;
  *) fail "GEOPROOF_CLOSED_LOOP must be true or false" ;;
esac
case "${REQUIRE_EXISTING_IMAGEWAM}" in
  true|false) ;;
  *) fail "GEOPROOF_REQUIRE_EXISTING_IMAGEWAM must be true or false" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the preregistered proof requires NUM_GPUS=8"
[[ "${STEPS}" -eq 500 && "${SEED}" -eq 42 ]] \
  || fail "the preregistered proof fixes STEPS=500 and SEED=42"
[[ "${CLOSED_LOOP_EPISODES}" -eq 5 ]] \
  || fail "the preregistered closed-loop screen fixes five episodes per task"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] \
  || fail "missing pinned LeRobot source: ${LEROBOT_SRC}/src/lerobot"
if [[ -d "${LEROBOT_SRC}/.git" ]]; then
  ACTUAL_LEROBOT_COMMIT="$(git -C "${LEROBOT_SRC}" rev-parse HEAD)"
  [[ "${ACTUAL_LEROBOT_COMMIT}" == "${LEROBOT_COMMIT}" ]] \
    || fail "LeRobot revision mismatch: expected=${LEROBOT_COMMIT} actual=${ACTUAL_LEROBOT_COMMIT}"
fi

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"

for path in \
  "${PROTOCOL}" \
  "${DATASET_ROOT}/meta/info.json" \
  "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" \
  "${BASE_CHECKPOINT}" \
  "${ACTION_INIT}" \
  "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}"; do
  [[ -f "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" \
  --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 \
  --hidden-dim 7680 \
  --validate-payloads 8

mkdir -p "${RUN_ROOT}/logs"
exec {LOCK_FD}>"${RUN_ROOT}/.fourway.lock"
flock -n "${LOCK_FD}" || fail "another four-way pipeline owns ${RUN_ROOT}/.fourway.lock"


PIPELINE_TRANSCRIPT="${RUN_ROOT}/logs/pipeline_console.log"
exec > >(tee -a -p "${PIPELINE_TRANSCRIPT}") 2>&1
echo "[robotwin-geoproof] pipeline_session_start=$(date -u +%Y-%m-%dT%H:%M:%SZ) mode=${MODE} run_id=${RUN_ID}"
AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
if [[ "${MODE}" == "train_and_audit" ]]; then
  (( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
    || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"


GEOPROOF_DATASET_ROOT="${DATASET_ROOT}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

import lerobot
from lerobot.datasets.lerobot_dataset import LeRobotDataset

print(f"[robotwin-geoproof] lerobot_source={Path(lerobot.__file__).resolve()}")
print(f"[robotwin-geoproof] lerobot_dataset={LeRobotDataset.__module__}")
root = Path(os.environ["GEOPROOF_DATASET_ROOT"])
probe = LeRobotDataset(
    repo_id=str(root),
    root=root,
    episodes=[0],
    download_videos=False,
    video_backend="pyav",
)
row = probe[0]
required = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
    "action",
)
missing = [key for key in required if key not in row]
if missing:
    raise KeyError(f"RoboTwin LeRobot v3 probe is missing fields: {missing}")
print(
    "[robotwin-geoproof] lerobot_probe="
    f"episodes={probe.num_episodes} frames={probe.num_frames} status=PASS"
)
PY

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoproof_sidecars.py \
  --protocol "${PROTOCOL}" \
  --mask-root "${MASK_ROOT}" \
  --geometry-root "${GEOMETRY_ROOT}" \
  --output "${RUN_ROOT}/sidecar_preflight.json" \
  2>&1 | tee "${RUN_ROOT}/logs/sidecar_preflight.log"

IMAGE_RUN="${RUN_ROOT}/imagewam"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
TARGET_RUN="${RUN_ROOT}/target3d_v54_imagewam"
GEO_RUN="${RUN_ROOT}/geoalign_imagewam"

COMMON_OVERRIDES=(
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}"
  "model.action_dit_pretrained_path=${ACTION_INIT}"
  "data.train.dataset_dirs=[${DATASET_ROOT}]"
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.train.pretrained_norm_stats=${DATASET_STATS}"
  "data.train.lerobot_v3_index_cache=null"
  "data.val.dataset_dirs=[${DATASET_ROOT}]"
  "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.val.pretrained_norm_stats=${DATASET_STATS}"
  "data.val.lerobot_v3_index_cache=null"
  "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[0,1,8,17,41]}"
  "data.train.val_set_proportion=0.1"
  "data.val.val_set_proportion=0.1"
  "++data.train.val_split_level=episode"
  "++data.val.val_split_level=episode"
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "learning_rate=5.0e-5"
  "action_learning_rate=5.0e-5"
  "video_learning_rate=1.0e-5"
  "proprio_learning_rate=5.0e-5"
  "warmup_steps=25"
  "max_steps=${STEPS}"
  "num_epochs=100"
  "save_every=${STEPS}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=false"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "seed=${SEED}"
  "resume=${BASE_CHECKPOINT}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

run_arm() {
  local label="$1"
  local task="$2"
  local output="$3"
  shift 3
  if [[ -f "${output}/checkpoints/weights/${STEP_TAG}.pt" ]]; then
    echo "[robotwin-geoproof] reuse completed ${label}: ${output}"
    return 0
  fi
  [[ "${MODE}" == "train_and_audit" ]] \
    || fail "audit_only is missing ${label} checkpoint: ${output}/checkpoints/weights/${STEP_TAG}.pt"
  echo "[robotwin-geoproof] train ${label} task=${task}"
  TASK="${task}" ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "${COMMON_OVERRIDES[@]}" \
      "output_dir=${output}" \
      "$@" \
      2>&1 | tee "${RUN_ROOT}/logs/train_${label}.log"
  [[ -f "${output}/checkpoints/weights/${STEP_TAG}.pt" ]] \
    || fail "${label} training returned without ${STEP_TAG}.pt"
}

if [[ "${REQUIRE_EXISTING_IMAGEWAM}" == "true" ]]; then
  [[ -f "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]] \
    || fail "remaining-three mode requires the completed ImageWAM checkpoint: ${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt"
  echo "[robotwin-geoproof] strict reuse completed imagewam: ${IMAGE_RUN}"
else
  run_arm imagewam \
    robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}"
fi
run_arm mask_imagewam \
  robotwin_flux2_klein_4b_mask_clean_imagewam "${MASK_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
run_arm target3d_v54_imagewam \
  robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam "${TARGET_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "target_learning_rate=1.0e-4" \
  "target_action_learning_rate=5.0e-5"
run_arm geoalign_imagewam \
  robotwin_flux2_klein_4b_mask_geoalign_clean_imagewam "${GEO_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "geometry_alignment_learning_rate=1.0e-4"

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoproof_fourway_contract.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${IMAGE_RUN}/config.yaml" \
  --mask "${MASK_RUN}/config.yaml" \
  --target3d "${TARGET_RUN}/config.yaml" \
  --geoalign "${GEO_RUN}/config.yaml" \
  --output "${RUN_ROOT}/training_contract.json" \
  2>&1 | tee "${RUN_ROOT}/logs/training_contract.log"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 7 )) || fail "endpoint audits require at least seven visible GPUs"

run_endpoint() {
  local label="$1"
  local run_dir="$2"
  local provider="$3"
  local gpu_id="$4"
  local report="${run_dir}/editing_audit/${provider}.json"
  mkdir -p "${run_dir}/editing_audit"
  if [[ -s "${report}" ]]; then
    echo "[robotwin-geoproof] reuse endpoint audit ${label}: ${report}"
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
      --mask-provider "${provider}" \
      --calibrated-geometry required \
      --geometry-eligible-samples "${EVAL_SAMPLES}" \
      --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
      --seed "${SEED}" \
      --device cuda:0 \
      --visualization-dir "${run_dir}/editing_audit/${provider}_visualizations" \
      2>&1 | tee "${RUN_ROOT}/logs/eval_${label}.log"
}

run_endpoint imagewam_mask_free "${IMAGE_RUN}" none "${GPU_IDS[0]}" & pid0=$!
run_endpoint mask_mask_free "${MASK_RUN}" none "${GPU_IDS[1]}" & pid1=$!
run_endpoint target3d_mask_free "${TARGET_RUN}" none "${GPU_IDS[2]}" & pid2=$!
run_endpoint geoalign_mask_free "${GEO_RUN}" none "${GPU_IDS[3]}" & pid3=$!
run_endpoint mask_oracle "${MASK_RUN}" dataset "${GPU_IDS[4]}" & pid4=$!
run_endpoint target3d_oracle "${TARGET_RUN}" dataset "${GPU_IDS[5]}" & pid5=$!
run_endpoint geoalign_oracle "${GEO_RUN}" dataset "${GPU_IDS[6]}" & pid6=$!

failed=0
for pid in "${pid0}" "${pid1}" "${pid2}" "${pid3}" "${pid4}" "${pid5}" "${pid6}"; do
  if ! wait "${pid}"; then failed=1; fi
done
(( failed == 0 )) || fail "one or more endpoint audits failed; inspect ${RUN_ROOT}/logs"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoproof_fourway.py \
  --imagewam "${IMAGE_RUN}/editing_audit/none.json" \
  --mask "${MASK_RUN}/editing_audit/none.json" \
  --target3d "${TARGET_RUN}/editing_audit/none.json" \
  --geoalign "${GEO_RUN}/editing_audit/none.json" \
  --mask-oracle "${MASK_RUN}/editing_audit/dataset.json" \
  --target3d-oracle "${TARGET_RUN}/editing_audit/dataset.json" \
  --geoalign-oracle "${GEO_RUN}/editing_audit/dataset.json" \
  --output "${RUN_ROOT}/endpoint_comparison.json" \
  2>&1 | tee "${RUN_ROOT}/logs/endpoint_comparison.log"

if [[ "${CLOSED_LOOP}" == "false" ]]; then
  echo "[robotwin-geoproof:done] endpoint-only ${RUN_ROOT}/endpoint_comparison.json"
  exit 0
fi

# RoboTwin rendering needs Vulkan in addition to CUDA.  Scheduler images may
# omit the NVIDIA graphics userspace even when training works, so activate the
# already-audited driver-matched bundle when present and then run an actual
# SAPIEN renderer probe before launching any rollout.
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${RUN_ROOT}/logs/vulkan_runtime.json"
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
    --output-json "${RUN_ROOT}/closed_loop_preflight.json" \
    >"${RUN_ROOT}/logs/closed_loop_preflight.log"

CLOSED_LOOP_TASKS="adjust_bottle,beat_block_hammer,handover_block,open_microwave,scan_object"
CKPT_TAG="$("${PYTHON_BIN}" -c \
  'import sys; from pathlib import Path; from experiments.robotwin.run_robotwin_manager import _resolve_ckpt_tag; print(_resolve_ckpt_tag(Path(sys.argv[1])))' \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt")"
CLOSED_LOOP_RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${CKPT_TAG}"

run_closed_loop() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local gpu_pair="$4"
  local summary="${CLOSED_LOOP_RESULT_ROOT}/closed_loop_${label}/summary.json"
  if [[ -s "${summary}" ]]; then
    echo "[robotwin-geoproof] reuse closed-loop ${label}: ${summary}"
    return 0
  fi
  echo "[robotwin-geoproof] closed-loop ${label} gpus=${gpu_pair}"
  env \
    TASK="${task_config}" \
    USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=2 \
    MAX_TASKS_PER_GPU=1 \
    PHASES='[clean]' \
    EVAL_NUM_EPISODES="${CLOSED_LOOP_EPISODES}" \
    ACTION_HORIZON=16 \
    REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=[${gpu_pair}]" \
      "EVALUATION.task_name='${CLOSED_LOOP_TASKS}'" \
      "EVALUATION.output_dir=${RUN_ROOT}/closed_loop_${label}" \
      "EVALUATION.num_inference_steps=${EVAL_INFERENCE_STEPS}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      2>&1 | tee "${RUN_ROOT}/logs/closed_loop_${label}.log"
  [[ -s "${summary}" ]] || fail "closed-loop ${label} returned without ${summary}"
}

run_closed_loop imagewam \
  robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}" "0,1" & cl_pid0=$!
run_closed_loop mask_imagewam \
  robotwin_flux2_klein_4b_mask_clean_imagewam "${MASK_RUN}" "2,3" & cl_pid1=$!
run_closed_loop target3d_v54_imagewam \
  robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam "${TARGET_RUN}" "4,5" & cl_pid2=$!
run_closed_loop geoalign_imagewam \
  robotwin_flux2_klein_4b_mask_geoalign_clean_imagewam "${GEO_RUN}" "6,7" & cl_pid3=$!

closed_loop_pids=("${cl_pid0}" "${cl_pid1}" "${cl_pid2}" "${cl_pid3}")
closed_loop_failed=0
for _ in "${closed_loop_pids[@]}"; do
  if ! wait -n "${closed_loop_pids[@]}"; then
    closed_loop_failed=1
    for pid in "${closed_loop_pids[@]}"; do
      kill "${pid}" 2>/dev/null || true
    done
    wait || true
    break
  fi
done
(( closed_loop_failed == 0 )) \
  || fail "one or more closed-loop screens failed; inspect ${RUN_ROOT}/logs"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoproof_closed_loop.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${CLOSED_LOOP_RESULT_ROOT}/closed_loop_imagewam/summary.json" \
  --mask "${CLOSED_LOOP_RESULT_ROOT}/closed_loop_mask_imagewam/summary.json" \
  --target3d "${CLOSED_LOOP_RESULT_ROOT}/closed_loop_target3d_v54_imagewam/summary.json" \
  --geoalign "${CLOSED_LOOP_RESULT_ROOT}/closed_loop_geoalign_imagewam/summary.json" \
  --output "${RUN_ROOT}/closed_loop_comparison.json" \
  2>&1 | tee "${RUN_ROOT}/logs/closed_loop_comparison.log"

echo "[robotwin-geoproof:done] endpoint=${RUN_ROOT}/endpoint_comparison.json closed_loop=${RUN_ROOT}/closed_loop_comparison.json"
