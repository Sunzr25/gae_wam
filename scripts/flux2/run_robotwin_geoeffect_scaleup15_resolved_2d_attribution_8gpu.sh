#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${ROBOTWIN_SCALEUP15_2D_PREFLIGHT_ONLY:-false}"
SEED=42
STEP=2345
SAVE_EVERY=469
WARMUP_STEPS=117
STEP_TAG="step_002345"
TASK_CONFIG="robotwin_flux2_klein_4b_mask_geoeffect_2d_clean_imagewam"
ARM_LABEL="geoeffect_2d_imagewam"

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${ROBOTWIN_DATA_ROOT}/robotwin_unified"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2"
SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
ATTRIBUTION_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_2d_attribution_v1.json"
PARENT_PROTOCOL="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/resolved_training_protocol.json"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
BASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
FLUX2_QWEN3_MODEL_SPEC="${MODEL_ROOT}/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ZERO_STAGE="${ZERO_STAGE:-1}"

OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2"
RUN_ID="robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
ARM_RUN="${RUN_ROOT}/${ARM_LABEL}"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
GEO3D_RUN="${RUN_ROOT}/geoeffect_imagewam"
PARENT_TRAINING_CONTRACT="${RUN_ROOT}/training_contract.json"
PARENT_COMPARISON="${RUN_ROOT}/threeway_clean_random_comparison.json"
TWO_D_TRAINING_CONTRACT="${ARM_RUN}/training_contract.json"
CLEAN_SEED_MANIFEST="${OUTPUT_ROOT}/protocol_prep/clean_seed_manifest/robotwin_expert_eval_seeds_v1.json"
RANDOM_SEED_MANIFEST="${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_v1/robotwin_expert_eval_seeds_v1.json"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_v1"
RESULT_TAG="robotwin_geoeffect_scaleup15_${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${RESULT_TAG}"
COMPARISON="${RUN_ROOT}/geoeffect_3d_vs_2d_attribution.json"

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_INDICES=(0 1 3 6 8 17 19 25 26 28 35 37 41 44 46)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"
TASK_INDEX_CSV="$(IFS=,; echo "${TASK_INDICES[*]}")"

fail() {
  echo "[scaleup15-2d:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "the frozen attribution comparison requires eight GPUs"
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "ROBOTWIN_SCALEUP15_2D_PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${ATTRIBUTION_PROTOCOL}" "${PARENT_PROTOCOL}" "${SIDECAR_AUDIT}" \
  "${DATASET_ROOT}/meta/info.json" "${DATASET_STATS}" \
  "${MASK_ROOT}/manifest.json" "${GEOMETRY_ROOT}/manifest.json" \
  "${BASE_CHECKPOINT}" "${ACTION_INIT}" "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" "${CLEAN_SEED_MANIFEST}"; do
  [[ -s "${path}" ]] || fail "missing prerequisite: ${path}"
done
if [[ "${PREFLIGHT_ONLY}" == "false" ]]; then
  for path in \
    "${PARENT_TRAINING_CONTRACT}" "${PARENT_COMPARISON}" "${RANDOM_SEED_MANIFEST}" \
    "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
    "${GEO3D_RUN}/checkpoints/weights/${STEP_TAG}.pt"; do
    [[ -s "${path}" ]] || fail "missing completed parent prerequisite: ${path}"
  done
fi
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source"

mkdir -p "${ARM_RUN}" "${RUN_ROOT}/logs" "${EVAL_ROOT}/logs" "${RESULT_ROOT}"
mkdir -p "${RUN_ROOT}/failed_attempts"
exec {LOCK_FD}>"${RUN_ROOT}/.scaleup15-2d-attribution.lock"
flock -n "${LOCK_FD}" || fail "another 2D attribution pipeline is active"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
(( AVAILABLE_KIB >= 100 * 1024 * 1024 )) \
  || fail "2D training requires at least 100 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

COMMON_OVERRIDES=(
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}"
  "model.action_dit_pretrained_path=${ACTION_INIT}"
  "data.train.dataset_dirs=[${DATASET_ROOT}]"
  "data.val.dataset_dirs=[${DATASET_ROOT}]"
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.train.qwen_context_len=512"
  "data.val.qwen_context_len=512"
  "data.train.pretrained_norm_stats=${DATASET_STATS}"
  "data.val.pretrained_norm_stats=${DATASET_STATS}"
  "data.train.lerobot_v3_index_cache=null"
  "data.val.lerobot_v3_index_cache=null"
  "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDEX_CSV}]}"
  "++data.val.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDEX_CSV}]}"
  "data.train.val_set_proportion=0.1"
  "data.val.val_set_proportion=0.1"
  "++data.train.val_split_level=episode"
  "++data.val.val_split_level=episode"
  "data.train.video_augmentation.random_resized_crop=null"
  "data.train.video_augmentation.rotate=null"
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "learning_rate=5.0e-5"
  "action_learning_rate=5.0e-5"
  "video_learning_rate=1.0e-5"
  "proprio_learning_rate=5.0e-5"
  "geometric_effect_learning_rate=1.0e-4"
  "lr_scheduler_type=cosine"
  "warmup_steps=${WARMUP_STEPS}"
  "max_steps=${STEP}"
  "stop_after_steps=null"
  "num_epochs=5"
  "save_every=${SAVE_EVERY}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "rank_timer_every=50"
  "seed=${SEED}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

PREFLIGHT_CONFIG="${ARM_RUN}.preflight.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" \
  "resume=${BASE_CHECKPOINT}" "output_dir=${ARM_RUN}" \
  "wandb.name=${RUN_ID}-${ARM_LABEL}" >"${PREFLIGHT_CONFIG}"

GEO3D_REFERENCE_CONFIG="${GEO3D_RUN}/config.yaml"
if [[ ! -s "${GEO3D_REFERENCE_CONFIG}" ]]; then
  GEO3D_REFERENCE_CONFIG="${GEO3D_RUN}.preflight.yaml"
fi
[[ -s "${GEO3D_REFERENCE_CONFIG}" ]] || fail "missing matched 3D reference config"

"${PYTHON_BIN}" - "${ATTRIBUTION_PROTOCOL}" "${PARENT_PROTOCOL}" \
  "${PREFLIGHT_CONFIG}" "${GEO3D_REFERENCE_CONFIG}" >"${RUN_ROOT}/logs/2d_attribution_preflight.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

attribution_path, parent_path, two_d_path, three_d_path = map(Path, sys.argv[1:])
attribution = json.loads(attribution_path.read_text(encoding="utf-8"))
assert attribution["format"] == "robotwin_geoeffect_scaleup15_2d_attribution_v1"
assert attribution["status"] == "preregistered_before_2d_training"
binding = attribution["parent_training_protocol"]
assert hashlib.sha256(parent_path.read_bytes()).hexdigest() == binding["sha256"]
two_d = OmegaConf.load(two_d_path)
three_d = OmegaConf.load(three_d_path)
assert bool(two_d.model.geometric_effect.enabled)
assert bool(three_d.model.geometric_effect.enabled)
assert bool(two_d.model.geometric_effect.teacher.enable_3d) is False
assert bool(three_d.model.geometric_effect.teacher.enable_3d) is True
checks = [
    "batch_size", "gradient_accumulation_steps", "max_steps", "num_epochs",
    "warmup_steps", "learning_rate", "action_learning_rate", "video_learning_rate",
    "proprio_learning_rate", "geometric_effect_learning_rate", "seed", "save_every",
]
for key in checks:
    assert OmegaConf.select(two_d, key) == OmegaConf.select(three_d, key), key
for key in [
    "model.geometric_effect.alignment",
    "model.geometric_effect.teacher.max_views",
    "data.train.episode_index_filter",
    "data.train.val_set_proportion",
    "data.train.val_split_level",
    "data.train.video_augmentation",
]:
    left = OmegaConf.select(two_d, key)
    right = OmegaConf.select(three_d, key)
    if OmegaConf.is_config(left):
        left = OmegaConf.to_container(left, resolve=True)
    if OmegaConf.is_config(right):
        right = OmegaConf.to_container(right, resolve=True)
    assert left == right, key
print(json.dumps({
    "status": "PASS",
    "two_d_enable_3d": False,
    "three_d_enable_3d": True,
    "matched_fields": checks,
}, indent=2, sort_keys=True))
PY

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[scaleup15-2d:preflight] PASS"
  exit 0
fi

resume_path="${BASE_CHECKPOINT}"
if [[ ! -s "${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" && -d "${ARM_RUN}/checkpoints/state" ]]; then
  latest_state="$(find "${ARM_RUN}/checkpoints/state" -mindepth 1 -maxdepth 1 -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  if [[ -n "${latest_state}" ]]; then
    resume_path="${ARM_RUN}/checkpoints/state/${latest_state}"
  fi
fi

TRAIN_LOG="${RUN_ROOT}/logs/train_${ARM_LABEL}.log"
if [[ ! -s "${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]]; then
  echo "[scaleup15-2d] train resume=${resume_path}; log=${TRAIN_LOG}"
  (
    TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}" "resume=${resume_path}" \
        "output_dir=${ARM_RUN}" "wandb.name=${RUN_ID}-${ARM_LABEL}"
  ) >>"${TRAIN_LOG}" 2>&1 &
  train_pid=$!
  while kill -0 "${train_pid}" 2>/dev/null; do
    sleep 60
    progress="$(grep -oE "step=[0-9]+/${STEP}" "${TRAIN_LOG}" | tail -n 1 || true)"
    echo "[scaleup15-2d:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
  done
  train_status=0
  wait "${train_pid}" || train_status=$?
  if (( train_status != 0 )); then
    tail -n 220 "${TRAIN_LOG}" >&2 || true
    fail "training exited status=${train_status}; inspect ${TRAIN_LOG}"
  fi
fi

CHECKPOINT="${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt"
STATE_DIR="${ARM_RUN}/checkpoints/state/${STEP_TAG}"
[[ -s "${CHECKPOINT}" ]] || fail "missing fixed epoch-5 checkpoint: ${CHECKPOINT}"
[[ -s "${STATE_DIR}/trainer_state.json" ]] || fail "missing final trainer state"

"${PYTHON_BIN}" - "${ATTRIBUTION_PROTOCOL}" "${PARENT_TRAINING_CONTRACT}" \
  "${PARENT_COMPARISON}" "${ARM_RUN}/config.yaml" "${CHECKPOINT}" "${STATE_DIR}" \
  "${TWO_D_TRAINING_CONTRACT}" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

from omegaconf import OmegaConf

protocol, parent_contract, parent_comparison, config_path, checkpoint, state_dir, output = map(Path, sys.argv[1:])
cfg = OmegaConf.load(config_path)
state = json.loads((state_dir / "trainer_state.json").read_text(encoding="utf-8"))
assert int(state["global_step"]) == 2345
assert int(cfg.max_steps) == 2345
assert int(cfg.warmup_steps) == 117
assert bool(cfg.model.geometric_effect.enabled)
assert bool(cfg.model.geometric_effect.teacher.enable_3d) is False
value = {
    "format": "robotwin_geoeffect_scaleup15_2d_training_contract_v1",
    "status": "PASS",
    "attribution_protocol": {
        "path": str(protocol.resolve()),
        "sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
    },
    "parent_training_contract": {
        "path": str(parent_contract.resolve()),
        "sha256": hashlib.sha256(parent_contract.read_bytes()).hexdigest(),
    },
    "parent_threeway_comparison": {
        "path": str(parent_comparison.resolve()),
        "sha256": hashlib.sha256(parent_comparison.read_bytes()).hexdigest(),
    },
    "config": str(config_path.resolve()),
    "checkpoint": str(checkpoint.resolve()),
    "checkpoint_size_bytes": checkpoint.stat().st_size,
    "global_step": int(state["global_step"]),
    "enable_3d": False,
    "fixed_epoch_selection": True,
}
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, output)
PY

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required for evaluation"

prepare_robotwin_runtime() {
  command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
  local driver_version runtime_dir ffmpeg_bin shim_dir
  driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
  [[ "${driver_version}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
  runtime_dir="${VULKAN_RUNTIME_ROOT}/${driver_version}"
  if [[ -f "${runtime_dir}/manifest.json" ]]; then
    env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
      "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
        --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
        >"${RUN_ROOT}/logs/2d_vulkan_runtime.json"
    export LD_LIBRARY_PATH="${runtime_dir}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export VK_ICD_FILENAMES="${runtime_dir}/nvidia_icd.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES="${runtime_dir}/10_nvidia.json"
    export SAPIEN_VULKAN_LIBRARY_PATH="${runtime_dir}/lib/libvulkan.so.1"
  fi
  ffmpeg_bin="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
  if [[ -z "${ffmpeg_bin}" ]]; then
    ffmpeg_bin="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  fi
  [[ -x "${ffmpeg_bin}" ]] || fail "ffmpeg is unavailable"
  if [[ "$(basename "${ffmpeg_bin}")" != "ffmpeg" ]]; then
    shim_dir="${RUN_ROOT}/runtime/bin"
    mkdir -p "${shim_dir}"
    ln -sfn "$(readlink -f "${ffmpeg_bin}")" "${shim_dir}/ffmpeg"
    ffmpeg_bin="${shim_dir}/ffmpeg"
  fi
  export PATH="$(dirname "${ffmpeg_bin}"):${PATH}"
  export IMAGEIO_FFMPEG_EXE="$(readlink -f "${ffmpeg_bin}")"
}

validate_manifest() {
  local path="$1" phase_config="$2"
  "${PYTHON_BIN}" - "${path}" "${phase_config}" "${TASK_CSV}" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
value = json.loads(path.read_text(encoding="utf-8"))
tasks = sys.argv[3].split(",")
assert value["format"] == "robotwin_expert_eval_seed_manifest_v1"
assert value["status"] == "frozen"
assert value["task_config"] == sys.argv[2]
assert value["selection_reads_policy_outputs"] is False
assert value["task_order"] == tasks
for task in tasks:
    rows = value["tasks"][task]["accepted"]
    assert len(rows) == 20 and len({int(row["seed"]) for row in rows}) == 20
PY
}

eval_complete() {
  local output="$1" phase="$2" task states
  [[ -s "${output}/summary.json" && ! -s "${output}/failed_tasks.txt" ]] || return 1
  for task in "${TASKS[@]}"; do
    states="${output}/${task}/episode_end_states.jsonl"
    [[ -s "${states}" && "$(wc -l <"${states}")" -eq 20 ]] || return 1
  done
  "${PYTHON_BIN}" - "${output}/summary.json" "${phase}" <<'PY'
import json, sys
from pathlib import Path
x=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert x["phases"] == [sys.argv[2]] and len(x["per_task"]) == 15
PY
}

run_eval_phase() {
  local phase="$1" manifest="$2"
  local output_name="closed_loop_${ARM_LABEL}_${phase}_epoch5_v1"
  local output="${RESULT_ROOT}/${output_name}"
  local log="${EVAL_ROOT}/logs/${output_name}.log"
  if eval_complete "${output}" "${phase}"; then
    echo "[scaleup15-2d] reuse phase=${phase}"
    return 0
  fi
  [[ ! -e "${output}" ]] || mv "${output}" "${RUN_ROOT}/failed_attempts/${output_name}__$(date -u +%Y%m%dT%H%M%SZ)"
  env TASK="${TASK_CONFIG}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${CHECKPOINT}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=8 MAX_TASKS_PER_GPU=2 PHASES="[${phase}]" \
    EVAL_NUM_EPISODES=20 ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]},${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_ROOT}/${output_name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${manifest}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" "model.geometric_effect.enabled=false" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" >"${log}" 2>&1 &
  local pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 60
    local completed=0 task
    for task in "${TASKS[@]}"; do
      [[ -s "${output}/${task}/episode_end_states.jsonl" ]] && completed=$((completed + 1))
    done
    echo "[scaleup15-2d:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) eval=${phase} completed=${completed}/15"
  done
  local status=0
  wait "${pid}" || status=$?
  (( status == 0 )) || { tail -n 200 "${log}" >&2 || true; fail "${phase} evaluation failed"; }
  eval_complete "${output}" "${phase}" || fail "incomplete ${phase} evaluation"
}

prepare_robotwin_runtime
validate_manifest "${CLEAN_SEED_MANIFEST}" demo_clean
validate_manifest "${RANDOM_SEED_MANIFEST}" demo_randomized
run_eval_phase clean "${CLEAN_SEED_MANIFEST}"
run_eval_phase random "${RANDOM_SEED_MANIFEST}"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_scaleup15_2d_attribution.py \
  --attribution-protocol "${ATTRIBUTION_PROTOCOL}" \
  --parent-training-contract "${PARENT_TRAINING_CONTRACT}" \
  --two-d-training-contract "${TWO_D_TRAINING_CONTRACT}" \
  --clean-seed-manifest "${CLEAN_SEED_MANIFEST}" \
  --random-seed-manifest "${RANDOM_SEED_MANIFEST}" \
  --mask-clean "${RESULT_ROOT}/closed_loop_mask_imagewam_clean_epoch5_v1/summary.json" \
  --geoeffect-2d-clean "${RESULT_ROOT}/closed_loop_geoeffect_2d_imagewam_clean_epoch5_v1/summary.json" \
  --geoeffect-3d-clean "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_clean_epoch5_v1/summary.json" \
  --mask-random "${RESULT_ROOT}/closed_loop_mask_imagewam_random_epoch5_v1/summary.json" \
  --geoeffect-2d-random "${RESULT_ROOT}/closed_loop_geoeffect_2d_imagewam_random_epoch5_v1/summary.json" \
  --geoeffect-3d-random "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_random_epoch5_v1/summary.json" \
  --output "${COMPARISON}" >"${RUN_ROOT}/logs/geoeffect_3d_vs_2d_attribution.log"

echo "[scaleup15-2d:done] checkpoint=${CHECKPOINT}"
echo "[scaleup15-2d:done] comparison=${COMPARISON}"
