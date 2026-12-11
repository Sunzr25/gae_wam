#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
STEPS="${ROBOTWIN_LONG_STEPS:-30000}"
STOP_AFTER_STEPS="${ROBOTWIN_LONG_STOP_AFTER_STEPS:-}"
SEED="${ROBOTWIN_LONG_SEED:-42}"
MODE="${ROBOTWIN_LONG_MODE:-train_and_eval}"
TRAIN_ARM="${ROBOTWIN_LONG_TRAIN_ARM:-all}"
PREFLIGHT_ONLY="${ROBOTWIN_LONG_PREFLIGHT_ONLY:-false}"
GATE_AFTER_GEOEFFECT="${ROBOTWIN_LONG_GATE_AFTER_GEOEFFECT:-false}"
RUN_ID="${ROBOTWIN_LONG_RUN_ID:-robotwin-geoeffect-threeway-s30000-seed42-r1}"
OUTPUT_ROOT="${ROBOTWIN_LONG_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
if [[ -n "${STOP_AFTER_STEPS}" ]]; then
  DEFAULT_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_threeway_checkpoint2500_v1.json"
else
  DEFAULT_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_threeway_long_v1.json"
fi
PROTOCOL="${ROBOTWIN_LONG_PROTOCOL:-${DEFAULT_PROTOCOL}}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
MASK_ROOT="${ROBOTWIN_LONG_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${ROBOTWIN_LONG_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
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
SAVE_EVERY="${ROBOTWIN_LONG_SAVE_EVERY:-2500}"
ENDPOINT_SAMPLES="${ROBOTWIN_LONG_ENDPOINT_SAMPLES:-128}"
EVAL_INFERENCE_STEPS="${ROBOTWIN_LONG_EVAL_INFERENCE_STEPS:-10}"
CLOSED_LOOP_EPISODES="${ROBOTWIN_LONG_CLOSED_LOOP_EPISODES:-20}"
MIN_FREE_GIB="${MIN_FREE_GIB:-200}"
CHECKPOINT_STEP="${STOP_AFTER_STEPS:-${STEPS}}"
STEP_TAG="$(printf 'step_%06d' "${CHECKPOINT_STEP}")"
RESULT_TAG="robotwin_geoeffect_long_${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${RESULT_TAG}"

fail() {
  echo "[robotwin-long:error] $*" >&2
  exit 2
}

case "${MODE}" in
  train_and_eval|train_only|eval_only) ;;
  *) fail "ROBOTWIN_LONG_MODE must be train_and_eval, train_only, or eval_only" ;;
esac
case "${TRAIN_ARM}" in
  all|imagewam|mask_imagewam|geoeffect_imagewam) ;;
  *) fail "ROBOTWIN_LONG_TRAIN_ARM must be all, imagewam, mask_imagewam, or geoeffect_imagewam" ;;
esac
case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "ROBOTWIN_LONG_PREFLIGHT_ONLY must be true or false" ;;
esac
case "${GATE_AFTER_GEOEFFECT}" in
  true|false) ;;
  *) fail "ROBOTWIN_LONG_GATE_AFTER_GEOEFFECT must be true or false" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the long comparison requires NUM_GPUS=8"
[[ "${STEPS}" -eq 30000 && "${SEED}" -eq 42 ]] \
  || fail "the preregistered long comparison fixes 30000 steps and seed 42"
if [[ -n "${STOP_AFTER_STEPS}" ]]; then
  [[ "${STOP_AFTER_STEPS}" =~ ^[0-9]+$ ]] \
    || fail "ROBOTWIN_LONG_STOP_AFTER_STEPS must be a positive integer"
  (( STOP_AFTER_STEPS > 0 && STOP_AFTER_STEPS <= STEPS )) \
    || fail "stop-after step must lie in [1, ${STEPS}]"
fi
[[ "${SAVE_EVERY}" -eq 2500 ]] \
  || fail "the preregistered long comparison fixes save_every=2500"
[[ "${ENDPOINT_SAMPLES}" -eq 128 ]] \
  || fail "the preregistered endpoint comparison fixes 128 samples"
[[ "${CLOSED_LOOP_EPISODES}" -eq 20 ]] \
  || fail "the preregistered closed loop fixes 20 scored episodes per task"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" \
  "${DATASET_ROOT}/meta/info.json" \
  "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" \
  "${BASE_CHECKPOINT}" \
  "${ACTION_INIT}" \
  "${DATASET_STATS}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}"; do
  [[ -f "${path}" ]] || fail "missing required long-run input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] \
  || fail "missing pinned LeRobot source: ${LEROBOT_SRC}/src/lerobot"

mkdir -p "${RUN_ROOT}/logs"
exec {LOCK_FD}>"${RUN_ROOT}/.threeway-long.lock"
flock -n "${LOCK_FD}" || fail "another three-way long pipeline is active"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
if [[ "${MODE}" != "eval_only" ]]; then
  (( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
    || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
fi
if [[ "${MODE}" == "train_and_eval" && "${TRAIN_ARM}" != "all" ]]; then
  fail "train_and_eval requires ROBOTWIN_LONG_TRAIN_ARM=all"
fi
if [[ "${GATE_AFTER_GEOEFFECT}" == "true" && "${TRAIN_ARM}" != "all" ]]; then
  fail "checkpoint comparison cannot mix a single resumed arm with unmatched checkpoints"
fi

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export HYDRA_FULL_ERROR=1

IMAGE_RUN="${RUN_ROOT}/imagewam"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"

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
  "warmup_steps=1500"
  "max_steps=${STEPS}"
  "stop_after_steps=${STOP_AFTER_STEPS:-null}"
  "num_epochs=300"
  "save_every=${SAVE_EVERY}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "seed=${SEED}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

resume_for_arm() {
  local run_dir="$1"
  local latest_state=""
  if [[ -d "${run_dir}/checkpoints/state" ]]; then
    latest_state="$(find "${run_dir}/checkpoints/state" -mindepth 1 -maxdepth 1 \
      -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  fi
  if [[ -n "${latest_state}" ]]; then
    local state_step="${latest_state#step_}"
    state_step="$((10#${state_step}))"
    (( state_step <= STEPS )) || fail "state beyond target: ${run_dir}/${latest_state}"
    local state_dir="${run_dir}/checkpoints/state/${latest_state}"
    local arm_name
    arm_name="$(basename "${run_dir}")"
    "${PYTHON_BIN}" - "${state_dir}" "${state_step}" "${NUM_GPUS}" \
      "${STEPS}" "1500" >"${RUN_ROOT}/logs/resume_state_audit_${arm_name}.json" <<'PY'
import json
import sys
from pathlib import Path

import torch

state_dir = Path(sys.argv[1]).resolve()
expected_step = int(sys.argv[2])
world_size = int(sys.argv[3])
max_steps = int(sys.argv[4])
warmup_steps = int(sys.argv[5])

trainer_path = state_dir / "trainer_state.json"
scheduler_path = state_dir / "scheduler.bin"
latest_path = state_dir / "latest"
for path in (trainer_path, scheduler_path, latest_path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"Missing resumable-state input: {path}")

trainer = json.loads(trainer_path.read_text(encoding="utf-8"))
if int(trainer.get("global_step", -1)) != expected_step:
    raise RuntimeError(f"Trainer step mismatch in {trainer_path}: {trainer}")
if int(trainer.get("epoch", -1)) < 0 or int(trainer.get("batch_in_epoch", -1)) < 0:
    raise RuntimeError(f"Dataloader resume position is missing: {trainer}")

model_subdir = state_dir / latest_path.read_text(encoding="utf-8").strip()
if not model_subdir.is_dir():
    raise RuntimeError(f"DeepSpeed state directory is missing: {model_subdir}")
model_states = list(model_subdir.glob("mp_rank_*_model_states.pt"))
optimizer_states = list(model_subdir.glob("*_optim_states.pt"))
random_states = list(state_dir.glob("random_states_*.pkl"))
if len(model_states) != 1 or model_states[0].stat().st_size < 1_000_000_000:
    raise RuntimeError(f"Invalid DeepSpeed model state: {model_states}")
if len(optimizer_states) != world_size or any(p.stat().st_size < 1_000_000_000 for p in optimizer_states):
    raise RuntimeError(
        f"Expected {world_size} complete optimizer shards, found {len(optimizer_states)}"
    )
if len(random_states) != world_size or any(p.stat().st_size <= 0 for p in random_states):
    raise RuntimeError(
        f"Expected {world_size} random-state shards, found {len(random_states)}"
    )

scheduler = torch.load(scheduler_path, map_location="cpu", weights_only=False)
if int(scheduler.get("last_epoch", -1)) != expected_step:
    raise RuntimeError(f"Scheduler step mismatch: {scheduler.get('last_epoch')}")
inner = scheduler.get("_schedulers", [])
if not inner or int(inner[-1].get("T_max", -1)) != max_steps - warmup_steps:
    raise RuntimeError("Scheduler horizon does not match the preregistered 30k run")

print(json.dumps({
    "status": "PASS",
    "state_dir": str(state_dir),
    "global_step": expected_step,
    "epoch": int(trainer["epoch"]),
    "batch_in_epoch": int(trainer["batch_in_epoch"]),
    "scheduler_last_epoch": int(scheduler["last_epoch"]),
    "scheduler_horizon_after_warmup": int(inner[-1]["T_max"]),
    "model_state_files": len(model_states),
    "optimizer_state_files": len(optimizer_states),
    "random_state_files": len(random_states),
    "state_size_bytes": sum(p.stat().st_size for p in state_dir.rglob("*") if p.is_file()),
}, indent=2, sort_keys=True))
PY
    echo "${state_dir}"
  else
    echo "${BASE_CHECKPOINT}"
  fi
}

arm_requested() {
  local label="$1"
  [[ "${TRAIN_ARM}" == "all" || "${TRAIN_ARM}" == "${label}" ]]
}

run_arm() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  shift 3
  local checkpoint="${run_dir}/checkpoints/weights/${STEP_TAG}.pt"
  local train_log="${RUN_ROOT}/logs/train_${label}.log"
  if [[ -s "${checkpoint}" ]]; then
    echo "[robotwin-long] reuse completed ${label}: ${checkpoint}"
    return 0
  fi
  [[ "${MODE}" != "eval_only" ]] \
    || fail "eval_only is missing ${label} checkpoint: ${checkpoint}"
  local resume_path
  resume_path="$(resume_for_arm "${run_dir}")"
  if [[ -d "${resume_path}" && -s "${run_dir}/config.yaml" ]]; then
    local resume_tag
    resume_tag="$(basename "${resume_path}")"
    local archived_config="${run_dir}/config.${resume_tag}.yaml"
    if [[ ! -e "${archived_config}" ]]; then
      cp -p "${run_dir}/config.yaml" "${archived_config}"
    fi
  fi
  echo "[robotwin-long] train ${label} resume=${resume_path} log=${train_log}"
  (
    TASK="${task_config}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}" \
        "resume=${resume_path}" \
        "output_dir=${run_dir}" \
        "$@"
  ) >>"${train_log}" 2>&1 &
  local train_pid=$!
  while kill -0 "${train_pid}" 2>/dev/null; do
    sleep 60
    local progress
    progress="$(grep -oE "step=[0-9]+/${STEPS}" "${train_log}" | tail -n 1 || true)"
    echo "[robotwin-long:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) label=${label} ${progress:-initializing}"
  done
  local train_status=0
  wait "${train_pid}" || train_status=$?
  if (( train_status != 0 )); then
    tail -n 200 "${train_log}" >&2 || true
    fail "${label} training exited status=${train_status}; inspect ${train_log}"
  fi
  [[ -s "${checkpoint}" ]] \
    || fail "${label} returned without ${checkpoint}"
}

compose_arm_config() {
  local task_config="$1"
  local run_dir="$2"
  shift 2
  "${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
    "task=${task_config}" \
    "${COMMON_OVERRIDES[@]}" \
    "resume=${BASE_CHECKPOINT}" \
    "output_dir=${run_dir}" \
    "$@" >"${run_dir}.preflight.yaml"
}

compose_arm_config robotwin_flux2_klein_4b_matched_clean_imagewam \
  "${IMAGE_RUN}" \
  "wandb.name=${RUN_ID}-imagewam"
compose_arm_config robotwin_flux2_klein_4b_mask_clean_imagewam \
  "${MASK_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "wandb.name=${RUN_ID}-mask"
compose_arm_config robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam \
  "${GEOEFFECT_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "geometric_effect_learning_rate=1.0e-4" \
  "wandb.name=${RUN_ID}-geoeffect"

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_threeway_long_contract.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${IMAGE_RUN}.preflight.yaml" \
  --mask "${MASK_RUN}.preflight.yaml" \
  --geoeffect "${GEOEFFECT_RUN}.preflight.yaml" \
  --output "${RUN_ROOT}/preflight_training_contract.json" \
  >"${RUN_ROOT}/logs/preflight_training_contract.log"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  if [[ "${MODE}" != "eval_only" ]]; then
    if arm_requested imagewam; then resume_for_arm "${IMAGE_RUN}" >/dev/null; fi
    if arm_requested geoeffect_imagewam; then resume_for_arm "${GEOEFFECT_RUN}" >/dev/null; fi
    if arm_requested mask_imagewam; then resume_for_arm "${MASK_RUN}" >/dev/null; fi
  fi
  echo "[robotwin-long:preflight] PASS run=${RUN_ROOT}"
  exit 0
fi

if arm_requested imagewam; then
  run_arm imagewam \
    robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}" \
    "wandb.name=${RUN_ID}-imagewam"
fi
if arm_requested geoeffect_imagewam; then
  run_arm geoeffect_imagewam \
    robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "geometric_effect_learning_rate=1.0e-4" \
    "wandb.name=${RUN_ID}-geoeffect"
fi
if [[ "${GATE_AFTER_GEOEFFECT}" == "true" ]]; then
  echo "[robotwin-long] checkpoint gate: evaluating ImageWAM vs GeoEffect before Mask"
  exec env \
    NUM_GPUS="${NUM_GPUS}" \
    ROBOTWIN_DUAL_RUN_ID="${RUN_ID}" \
    ROBOTWIN_DUAL_OUTPUT_ROOT="${OUTPUT_ROOT}" \
    ROBOTWIN_DUAL_PROTOCOL="${PROTOCOL}" \
    ROBOTWIN_DUAL_CHECKPOINT_STEP="${CHECKPOINT_STEP}" \
    ROBOTWIN_DUAL_DATASET_ROOT="${DATASET_ROOT}" \
    ROBOTWIN_DUAL_MASK_ROOT="${MASK_ROOT}" \
    ROBOTWIN_DUAL_GEOMETRY_ROOT="${GEOMETRY_ROOT}" \
    DATASET_STATS="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    bash scripts/flux2/run_eval_robotwin_image_geoeffect_checkpoint_gate_8gpu.sh
fi
if arm_requested mask_imagewam; then
  run_arm mask_imagewam \
    robotwin_flux2_klein_4b_mask_clean_imagewam "${MASK_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "wandb.name=${RUN_ID}-mask"
fi

if [[ "${MODE}" == "train_only" ]]; then
  echo "[robotwin-long:done] training-only arm=${TRAIN_ARM} target_step=${STEPS}"
  exit 0
fi

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_threeway_long_contract.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${IMAGE_RUN}/config.yaml" \
  --mask "${MASK_RUN}/config.yaml" \
  --geoeffect "${GEOEFFECT_RUN}/config.yaml" \
  --output "${RUN_ROOT}/training_contract.json" \
  >"${RUN_ROOT}/logs/training_contract.log"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "evaluation requires eight visible GPUs"

run_endpoint() {
  local label="$1"
  local run_dir="$2"
  local provider="$3"
  local gpu_id="$4"
  local report="${run_dir}/editing_audit/${provider}.json"
  local log="${RUN_ROOT}/logs/endpoint_${label}_${provider}.log"
  mkdir -p "${run_dir}/editing_audit"
  if [[ -s "${report}" ]]; then
    echo "[robotwin-long] reuse endpoint ${label}/${provider}: ${report}"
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
      --geometry-eligible-samples "${ENDPOINT_SAMPLES}" \
      --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
      --seed "${SEED}" \
      --device cuda:0 \
      --visualization-dir "${run_dir}/editing_audit/${provider}_visualizations" \
      >"${log}" 2>&1
}

run_endpoint imagewam "${IMAGE_RUN}" none "${GPU_IDS[0]}" & ep0=$!
run_endpoint mask "${MASK_RUN}" none "${GPU_IDS[1]}" & ep1=$!
run_endpoint geoeffect "${GEOEFFECT_RUN}" none "${GPU_IDS[2]}" & ep2=$!
run_endpoint mask "${MASK_RUN}" dataset "${GPU_IDS[3]}" & ep3=$!
run_endpoint geoeffect "${GEOEFFECT_RUN}" dataset "${GPU_IDS[4]}" & ep4=$!
endpoint_failed=0
for pid in "${ep0}" "${ep1}" "${ep2}" "${ep3}" "${ep4}"; do
  if ! wait "${pid}"; then endpoint_failed=1; fi
done
(( endpoint_failed == 0 )) \
  || fail "one or more endpoint audits failed; inspect ${RUN_ROOT}/logs"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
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

run_closed_loop() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local gpu_pair="$4"
  local summary="${RESULT_ROOT}/closed_loop_${label}/summary.json"
  local log="${RUN_ROOT}/logs/closed_loop_${label}.log"
  local -a method_overrides=()
  if [[ "${label}" == "geoeffect_imagewam" ]]; then
    # GeoEffect is a training-only objective. Do not instantiate its heads in
    # deployment; the trained ImageWAM policy weights remain in the checkpoint.
    method_overrides+=("model.geometric_effect.enabled=false")
  fi
  if [[ -s "${summary}" ]]; then
    echo "[robotwin-long] reuse closed loop ${label}: ${summary}"
    return 0
  fi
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
  "${GPU_IDS[0]},${GPU_IDS[1]}" & cl0=$!
run_closed_loop mask_imagewam \
  robotwin_flux2_klein_4b_mask_clean_imagewam "${MASK_RUN}" \
  "${GPU_IDS[2]},${GPU_IDS[3]}" & cl1=$!
run_closed_loop geoeffect_imagewam \
  robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
  "${GPU_IDS[4]},${GPU_IDS[5]}" & cl2=$!
closed_loop_failed=0
for pid in "${cl0}" "${cl1}" "${cl2}"; do
  if ! wait "${pid}"; then closed_loop_failed=1; fi
done
(( closed_loop_failed == 0 )) \
  || fail "one or more closed-loop evaluations failed; inspect ${RUN_ROOT}/logs"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_threeway_long.py \
  --protocol "${PROTOCOL}" \
  --imagewam-endpoint "${IMAGE_RUN}/editing_audit/none.json" \
  --mask-endpoint "${MASK_RUN}/editing_audit/none.json" \
  --geoeffect-endpoint "${GEOEFFECT_RUN}/editing_audit/none.json" \
  --imagewam-summary "${RESULT_ROOT}/closed_loop_imagewam/summary.json" \
  --mask-summary "${RESULT_ROOT}/closed_loop_mask_imagewam/summary.json" \
  --geoeffect-summary "${RESULT_ROOT}/closed_loop_geoeffect_imagewam/summary.json" \
  --output "${RUN_ROOT}/threeway_comparison.json" \
  >"${RUN_ROOT}/logs/threeway_comparison.log"

echo "[robotwin-long:done] run=${RUN_ROOT}"
echo "[robotwin-long:done] comparison=${RUN_ROOT}/threeway_comparison.json"
