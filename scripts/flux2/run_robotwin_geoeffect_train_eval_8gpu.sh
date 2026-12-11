#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
VARIANT="${GEOEFFECT_VARIANT:-full}"
STEPS="${GEOEFFECT_STEPS:-500}"
SEED="${GEOEFFECT_SEED:-42}"
PREFLIGHT_ONLY="${GEOEFFECT_PREFLIGHT_ONLY:-false}"
RUN_ID="${GEOPROOF_RUN_ID:-robotwin-geoproof-fourway-s500-seed42-r1}"
OUTPUT_ROOT="${GEOPROOF_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoproof}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
MASK_ROOT="${GEOEFFECT_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${GEOEFFECT_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ZERO_STAGE="${ZERO_STAGE:-1}"
EVAL_SAMPLES="${GEOEFFECT_ENDPOINT_SAMPLES:-32}"
EVAL_INFERENCE_STEPS="${GEOEFFECT_EVAL_INFERENCE_STEPS:-10}"
CLOSED_LOOP_EPISODES="${GEOEFFECT_CLOSED_LOOP_EPISODES:-5}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoproof_${RUN_ID}"

fail() {
  echo "[robotwin-geoeffect:error] $*" >&2
  exit 2
}

case "${VARIANT}" in
  full)
    TASK_CONFIG="robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam"
    ARM_LABEL="geoeffect_imagewam"
    ;;
  2d)
    TASK_CONFIG="robotwin_flux2_klein_4b_mask_geoeffect_2d_clean_imagewam"
    ARM_LABEL="geoeffect_2d_imagewam"
    ;;
  *) fail "GEOEFFECT_VARIANT must be full or 2d" ;;
esac
case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "GEOEFFECT_PREFLIGHT_ONLY must be true or false" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this matched screen requires NUM_GPUS=8"
[[ "${STEPS}" -eq 500 && "${SEED}" -eq 42 ]] \
  || fail "the matched screen fixes 500 optimizer steps and seed 42"
[[ "${CLOSED_LOOP_EPISODES}" -eq 5 ]] \
  || fail "the mechanism screen fixes five episodes per task"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

MASK_RUN="${RUN_ROOT}/mask_imagewam"
ARM_RUN="${RUN_ROOT}/${ARM_LABEL}"
MASK_SUMMARY="${RESULT_ROOT}/closed_loop_mask_imagewam/summary.json"
ARM_SUMMARY="${RESULT_ROOT}/closed_loop_${ARM_LABEL}/summary.json"

for path in \
  "${DATASET_ROOT}/meta/info.json" \
  "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" \
  "${BASE_CHECKPOINT}" \
  "${ACTION_INIT}" \
  "${DATASET_STATS}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" \
  "${MASK_RUN}/checkpoints/weights/step_000500.pt" \
  "${MASK_SUMMARY}"; do
  [[ -f "${path}" ]] || fail "missing required matched input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] \
  || fail "missing pinned LeRobot source: ${LEROBOT_SRC}/src/lerobot"

mkdir -p "${RUN_ROOT}/logs" "${ARM_RUN}"
if ! flock -n "${RUN_ROOT}/.fourway.lock" -c true; then
  fail "the current GeoProof/GeoAlign pipeline still owns .fourway.lock"
fi
exec {LOCK_FD}>"${RUN_ROOT}/.geoeffect.lock"
flock -n "${LOCK_FD}" || fail "another GeoEffect pipeline is already active"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
(( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

GEOEFFECT_TASK_CONFIG="${TASK_CONFIG}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

from hydra import compose, initialize_config_dir
from gae_wam.models.backbones.geometric_effect_alignment import (
    GeometricEffectAlignment,
    TargetGeometryEffectTeacher,
)

config_dir = Path("configs").resolve()
with initialize_config_dir(config_dir=str(config_dir), version_base=None):
    cfg = compose(
        config_name="train",
        overrides=[f"task={os.environ['GEOEFFECT_TASK_CONFIG']}"],
    )
assert cfg.model.geometric_effect.enabled is True
assert cfg.model.geometric_effect.teacher.max_views == 3
assert cfg.model.geometric_effect.alignment.detach_context is True
assert cfg.geometric_effect_learning_rate == 1.0e-4
assert GeometricEffectAlignment is not None
assert TargetGeometryEffectTeacher is not None
print(
    "[robotwin-geoeffect] config/import preflight: PASS "
    f"enable_3d={cfg.model.geometric_effect.teacher.enable_3d}"
)
PY

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[robotwin-geoeffect:preflight] PASS variant=${VARIANT} run=${ARM_RUN}"
  exit 0
fi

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
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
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
  "geometric_effect_learning_rate=1.0e-4"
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
  "output_dir=${ARM_RUN}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

TRAIN_LOG="${RUN_ROOT}/logs/train_${ARM_LABEL}.log"
if [[ ! -s "${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]]; then
  echo "[robotwin-geoeffect] training ${ARM_LABEL}; detailed_log=${TRAIN_LOG}"
  (
    TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}"
  ) >"${TRAIN_LOG}" 2>&1 &
  train_pid=$!
  while kill -0 "${train_pid}" 2>/dev/null; do
    sleep 60
    progress="$(grep -oE 'step=[0-9]+/500' "${TRAIN_LOG}" | tail -n 1 || true)"
    echo "[robotwin-geoeffect:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing training}"
  done
  train_status=0
  wait "${train_pid}" || train_status=$?
  if (( train_status != 0 )); then
    tail -n 160 "${TRAIN_LOG}" >&2 || true
    fail "training exited status=${train_status}; inspect ${TRAIN_LOG}"
  fi
else
  echo "[robotwin-geoeffect] reuse ${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt"
fi
[[ -s "${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]] \
  || fail "training returned without ${STEP_TAG}.pt"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "evaluation requires eight visible GPUs"

run_endpoint() {
  local provider="$1"
  local gpu_id="$2"
  local report="${ARM_RUN}/editing_audit/${provider}.json"
  local log="${RUN_ROOT}/logs/eval_${ARM_LABEL}_${provider}.log"
  mkdir -p "${ARM_RUN}/editing_audit"
  if [[ -s "${report}" ]]; then
    echo "[robotwin-geoeffect] reuse endpoint ${provider}: ${report}"
    return 0
  fi
  env \
    -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT \
    -u TORCHELASTIC_RUN_ID -u TORCHELASTIC_RESTART_COUNT \
    -u TORCHELASTIC_MAX_RESTARTS -u TORCHELASTIC_ERROR_FILE \
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    "${PYTHON_BIN}" scripts/analysis/evaluate_mask_imagewam_endpoint.py \
      --config "${ARM_RUN}/config.yaml" \
      --checkpoint "${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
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
      --visualization-dir "${ARM_RUN}/editing_audit/${provider}_visualizations" \
      >"${log}" 2>&1
}

run_endpoint none "${GPU_IDS[0]}" & endpoint_pid0=$!
run_endpoint dataset "${GPU_IDS[1]}" & endpoint_pid1=$!
endpoint_failed=0
for pid in "${endpoint_pid0}" "${endpoint_pid1}"; do
  if ! wait "${pid}"; then endpoint_failed=1; fi
done
(( endpoint_failed == 0 )) \
  || fail "endpoint audit failed; inspect logs/eval_${ARM_LABEL}_*.log"

# Prepare the same renderer/ffmpeg contract used by the completed Mask screen.
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${RUN_ROOT}/logs/geoeffect_vulkan_runtime.json"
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

CLOSED_LOOP_TASKS="adjust_bottle,beat_block_hammer,handover_block,open_microwave,scan_object"
CLOSED_LOOP_LOG="${RUN_ROOT}/logs/closed_loop_${ARM_LABEL}.log"
if [[ ! -s "${ARM_SUMMARY}" ]]; then
  echo "[robotwin-geoeffect] closed-loop ${ARM_LABEL}; detailed_log=${CLOSED_LOOP_LOG}"
  env \
    TASK="${TASK_CONFIG}" \
    USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=8 \
    MAX_TASKS_PER_GPU=1 \
    PHASES='[clean]' \
    EVAL_NUM_EPISODES="${CLOSED_LOOP_EPISODES}" \
    ACTION_HORIZON=16 \
    REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]},${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
      "EVALUATION.task_name='${CLOSED_LOOP_TASKS}'" \
      "EVALUATION.output_dir=${RUN_ROOT}/closed_loop_${ARM_LABEL}" \
      "EVALUATION.num_inference_steps=${EVAL_INFERENCE_STEPS}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" \
      "model.geometric_effect.enabled=false" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${CLOSED_LOOP_LOG}" 2>&1
else
  echo "[robotwin-geoeffect] reuse closed-loop summary: ${ARM_SUMMARY}"
fi
[[ -s "${ARM_SUMMARY}" ]] \
  || fail "closed-loop returned without ${ARM_SUMMARY}"

COMPARISON="${RUN_ROOT}/${ARM_LABEL}_vs_mask_screen.json"
"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_screen.py \
  --baseline "${MASK_SUMMARY}" \
  --candidate "${ARM_SUMMARY}" \
  --output "${COMPARISON}" \
  >"${RUN_ROOT}/logs/compare_${ARM_LABEL}_vs_mask.log"

echo "[robotwin-geoeffect:done] checkpoint=${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt"
echo "[robotwin-geoeffect:done] endpoint=${ARM_RUN}/editing_audit/none.json"
echo "[robotwin-geoeffect:done] comparison=${COMPARISON}"
