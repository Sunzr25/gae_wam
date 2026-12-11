#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${ROBOTWIN_SCALEUP15_PREFLIGHT_ONLY:-false}"
MODE="${ROBOTWIN_SCALEUP15_MODE:-train_and_eval}"
CONTRACT_VARIANT="${ROBOTWIN_SCALEUP15_CONTRACT_VARIANT:-primary_v1}"
SEED=42

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${ROBOTWIN_DATA_ROOT}/robotwin_unified"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_PROMPT_MANIFEST="${PREP_ROOT}/qwen_prompts_clean_len512.json"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
BASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
FLUX2_QWEN3_MODEL_SPEC="${MODEL_ROOT}/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ZERO_STAGE="${ZERO_STAGE:-1}"

case "${CONTRACT_VARIANT}" in
  primary_v1)
    PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_threeway_epoch5_v1.json"
    SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_v1/sidecar_audit.json"
    RUN_ID="robotwin-geoeffect-scaleup15-epoch5-seed42-r1"
    OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15"
    STEP=2270
    SAVE_EVERY=454
    WARMUP_STEPS=113
    MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_clean_v1"
    GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_clean_v1"
    CLEAN_SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long/robotwin-geoeffect-threeway-s30000-seed42-r1/step2500_scaleup15_closed_loop_v1_r1/seed_manifest/robotwin_expert_eval_seeds_v1.json"
    TASK_INDICES=(0 1 3 6 8 11 17 19 26 28 35 37 41 44 46)
    TASKS=(
      adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
      handover_block lift_pot open_microwave pick_dual_bottles
      place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
      scan_object stack_blocks_three stack_bowls_three
    )
    ;;
  resolved_v2)
    PROTOCOL="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/resolved_training_protocol.json"
    SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
    RUN_ID="robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
    OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2"
    STEP=2345
    SAVE_EVERY=469
    WARMUP_STEPS=117
    MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
    GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2"
    CLEAN_SEED_MANIFEST="${OUTPUT_ROOT}/protocol_prep/clean_seed_manifest/robotwin_expert_eval_seeds_v1.json"
    TASK_INDICES=(0 1 3 6 8 17 19 25 26 28 35 37 41 44 46)
    TASKS=(
      adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
      handover_block open_microwave pick_dual_bottles place_can_basket
      place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
      scan_object stack_blocks_three stack_bowls_three
    )
    ;;
  *)
    echo "[scaleup15-epoch5:error] ROBOTWIN_SCALEUP15_CONTRACT_VARIANT must be primary_v1 or resolved_v2" >&2
    exit 2
    ;;
esac

RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
IMAGE_RUN="${RUN_ROOT}/imagewam"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"
GEOEFFECT_NOMASK_RUN="${RUN_ROOT}/geoeffect_nomask_imagewam"
STEP_TAG="$(printf 'step_%06d' "${STEP}")"
RANDOM_SEED_ROOT="${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_v1"
RANDOM_SEED_MANIFEST="${RANDOM_SEED_ROOT}/robotwin_expert_eval_seeds_v1.json"
RANDOM_CANDIDATE_START=5800000
RANDOM_MAX_CANDIDATES=1200
EPISODES=20

RESULT_TAG="$(basename "${OUTPUT_ROOT}")_${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${RESULT_TAG}"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_v1"
COMPARISON="${RUN_ROOT}/threeway_clean_random_comparison.json"

TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"
TASK_INDEX_CSV="$(IFS=,; echo "${TASK_INDICES[*]}")"

fail() {
  echo "[scaleup15-epoch5:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "ROBOTWIN_SCALEUP15_PREFLIGHT_ONLY must be true or false" ;; esac
case "${MODE}" in
  train_and_eval|train_only|eval_only|geoeffect_only|geoeffect_nomask_only) ;;
  *) fail "ROBOTWIN_SCALEUP15_MODE must be train_and_eval, train_only, eval_only, geoeffect_only, or geoeffect_nomask_only" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the preregistered comparison requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ "${#TASKS[@]}" -eq 15 && "${#TASK_INDICES[@]}" -eq 15 ]] || fail "expected exactly 15 tasks"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" \
  "${DATASET_ROOT}/meta/info.json" \
  "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" \
  "${BASE_CHECKPOINT}" \
  "${ACTION_INIT}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" \
  "${CLEAN_SEED_MANIFEST}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"
[[ -d "${ROBOTWIN_VENDOR_ROOT}" ]] || fail "missing RoboTwin checkout: ${ROBOTWIN_VENDOR_ROOT}"

mkdir -p "${RUN_ROOT}/logs" "${EVAL_ROOT}/logs" "${RANDOM_SEED_ROOT}" "${RESULT_ROOT}"
if [[ "${MODE}" == "geoeffect_only" ]]; then


  mkdir -p "${GEOEFFECT_RUN}"
  exec {LOCK_FD}>"${GEOEFFECT_RUN}/.scaleup15-geoeffect-only.lock"
  flock -n "${LOCK_FD}" || fail "another standalone GeoEffect trainer is active"
elif [[ "${MODE}" == "geoeffect_nomask_only" ]]; then
  mkdir -p "${GEOEFFECT_NOMASK_RUN}"
  exec {LOCK_FD}>"${GEOEFFECT_NOMASK_RUN}/.scaleup15-geoeffect-nomask-only.lock"
  flock -n "${LOCK_FD}" || fail "another standalone mask-free GeoEffect trainer is active"
else
  exec {LOCK_FD}>"${RUN_ROOT}/.scaleup15-epoch5.lock"
  flock -n "${LOCK_FD}" || fail "another scaleup15 epoch-5 pipeline is active"
fi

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
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "learning_rate=5.0e-5"
  "action_learning_rate=5.0e-5"
  "video_learning_rate=1.0e-5"
  "proprio_learning_rate=5.0e-5"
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
  "${IMAGE_RUN}" "wandb.name=${RUN_ID}-imagewam"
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
compose_arm_config robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
  "${GEOEFFECT_NOMASK_RUN}" \
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
  "geometric_effect_learning_rate=1.0e-4" \
  "wandb.name=${RUN_ID}-geoeffect-nomask"

audit_args=(
  --protocol "${PROTOCOL}"
  --imagewam "${IMAGE_RUN}.preflight.yaml"
  --mask "${MASK_RUN}.preflight.yaml"
  --geoeffect "${GEOEFFECT_RUN}.preflight.yaml"
  --sidecar-audit "${SIDECAR_AUDIT}"
  --output "${RUN_ROOT}/preflight_training_contract.json"
)
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  audit_args+=(--allow-pending-sidecar)
else
  audit_args+=(--verify-large-input-hashes)
fi
"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_scaleup15_contract.py \
  "${audit_args[@]}" >"${RUN_ROOT}/logs/preflight_training_contract.log"

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_nomask_continuation_contract.py \
  --reference-config "${IMAGE_RUN}.preflight.yaml" \
  --method-config "${GEOEFFECT_NOMASK_RUN}.preflight.yaml" \
  --released-policy "${BASE_CHECKPOINT}" \
  --sidecar-audit "${SIDECAR_AUDIT}" \
  --output "${RUN_ROOT}/preflight_geoeffect_nomask_contract.json" \
  >"${RUN_ROOT}/logs/preflight_geoeffect_nomask_contract.log"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[scaleup15-epoch5:preflight] PASS config and protocol; sidecar may still be pending"
  exit 0
fi


[[ -s "${SIDECAR_AUDIT}" ]] || fail "strict sidecar audit is missing"
[[ -s "${MASK_ROOT}/manifest.json" ]] || fail "strict mask sidecar is missing"
[[ -s "${GEOMETRY_ROOT}/manifest.json" ]] || fail "strict geometry sidecar is missing"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
if [[ "${MODE}" != "eval_only" ]]; then
  (( AVAILABLE_KIB >= 250 * 1024 * 1024 )) \
    || fail "training requires at least 250 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
fi

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" \
  --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 --hidden-dim 7680 --validate-payloads 16 \
  >"${RUN_ROOT}/logs/qwen_cache_audit.json"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

prepare_robotwin_runtime() {
  command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
  local driver_version
  driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
  [[ "${driver_version}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
  local runtime_dir="${VULKAN_RUNTIME_ROOT}/${driver_version}"
  if [[ -f "${runtime_dir}/manifest.json" ]]; then
    env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
      "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
        --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
        >"${RUN_ROOT}/logs/vulkan_runtime.json"
    export LD_LIBRARY_PATH="${runtime_dir}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    export VK_ICD_FILENAMES="${runtime_dir}/nvidia_icd.json"
    export __EGL_VENDOR_LIBRARY_FILENAMES="${runtime_dir}/10_nvidia.json"
    export SAPIEN_VULKAN_LIBRARY_PATH="${runtime_dir}/lib/libvulkan.so.1"
  fi

  local ffmpeg_bin="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
  if [[ -z "${ffmpeg_bin}" ]]; then
    ffmpeg_bin="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
  fi
  [[ -x "${ffmpeg_bin}" ]] || fail "ffmpeg is unavailable: ${ffmpeg_bin}"
  if [[ "$(basename "${ffmpeg_bin}")" != "ffmpeg" ]]; then
    local shim_dir="${RUN_ROOT}/runtime/bin"
    mkdir -p "${shim_dir}"
    ln -sfn "$(readlink -f "${ffmpeg_bin}")" "${shim_dir}/ffmpeg"
    ffmpeg_bin="${shim_dir}/ffmpeg"
  fi
  export PATH="$(dirname "${ffmpeg_bin}"):${PATH}"
  export IMAGEIO_FFMPEG_EXE="$(readlink -f "${ffmpeg_bin}")"

  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
    "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
      --require collection \
      --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
      --robotwin-python "${PYTHON_BIN}" \
      --output-json "${RUN_ROOT}/robotwin_runtime_preflight.json" \
      >"${RUN_ROOT}/logs/robotwin_runtime_preflight.log"
}

seed_shard_is_complete() {
  local shard="$1"
  local expected_task="$2"
  "${PYTHON_BIN}" - "${shard}" "${expected_task}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
task = sys.argv[2]
value = json.loads(path.read_text(encoding="utf-8"))
assert value["format"] == "robotwin_expert_eval_seed_shard_v1"
assert value["status"] == "complete"
assert value["task_name"] == task
assert value["task_config"] == "demo_randomized"
assert value["episodes_per_task"] == 20
assert value["candidate_start"] == 5800000
assert value["instruction_seed"] == 42
assert value["selection_method"] == "official_expert_play_once"
assert value["policy_checkpoint"] is None
assert value["candidate_denominator"] == value["candidate_end_exclusive"] - value["candidate_start"]
rows = value["accepted"]
assert len(rows) == 20
assert len({int(row["seed"]) for row in rows}) == 20
PY
}

archive_partial() {
  local path="$1"
  local category="$2"
  [[ -e "${path}" ]] || return 0
  local archive_root="${RUN_ROOT}/failed_attempts/${category}"
  local stamp
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "${archive_root}"
  local target="${archive_root}/$(basename "${path}")__${stamp}"
  local suffix=0
  while [[ -e "${target}" ]]; do
    suffix=$((suffix + 1))
    target="${archive_root}/$(basename "${path}")__${stamp}_${suffix}"
  done
  mv "${path}" "${target}"
  echo "[scaleup15-epoch5] preserved partial artifact ${path} -> ${target}"
}

validate_frozen_manifest() {
  local path="$1"
  local task_config="$2"
  "${PYTHON_BIN}" - "${path}" "${task_config}" "${TASK_CSV}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]).resolve()
task_config = sys.argv[2]
tasks = sys.argv[3].split(",")
value = json.loads(path.read_text(encoding="utf-8"))
assert value["format"] == "robotwin_expert_eval_seed_manifest_v1"
assert value["status"] == "frozen"
assert value["task_config"] == task_config
assert value["episodes_per_task"] == 20
assert value["instruction_seed"] == 42
assert value["task_order"] == tasks
assert value["selection_reads_policy_outputs"] is False
for task in tasks:
    rows = value["tasks"][task]["accepted"]
    assert len(rows) == 20
    assert len({int(row["seed"]) for row in rows}) == 20
print(json.dumps({
    "status": "PASS",
    "path": str(path),
    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    "task_config": task_config,
    "tasks": len(tasks),
    "episodes": len(tasks) * 20,
}, indent=2, sort_keys=True))
PY
}

prepare_random_seed_manifest() {
  validate_frozen_manifest "${CLEAN_SEED_MANIFEST}" demo_clean \
    >"${RUN_ROOT}/logs/clean_seed_manifest_audit.json"
  if [[ -s "${RANDOM_SEED_MANIFEST}" ]]; then
    if validate_frozen_manifest "${RANDOM_SEED_MANIFEST}" demo_randomized \
      >"${RUN_ROOT}/logs/random_seed_manifest_audit.json"; then
      echo "[scaleup15-epoch5] reuse frozen randomized seed manifest"
      return 0
    fi
    archive_partial "${RANDOM_SEED_MANIFEST}" random_seed_manifest
  fi

  echo "[scaleup15-epoch5] selecting policy-independent randomized seeds before training"
  local batch_start offset position task shard log
  for ((batch_start=0; batch_start<${#TASKS[@]}; batch_start+=8)); do
    local -a pids=()
    local -a launched_tasks=()
    for ((offset=0; offset<8 && batch_start+offset<${#TASKS[@]}; offset+=1)); do
      position=$((batch_start + offset))
      task="${TASKS[position]}"
      shard="${RANDOM_SEED_ROOT}/${task}.json"
      log="${EVAL_ROOT}/logs/random_seed_select_${task}.log"
      if [[ -s "${shard}" ]]; then
        if seed_shard_is_complete "${shard}" "${task}"; then
          echo "[scaleup15-epoch5] reuse randomized seed shard task=${task}"
          continue
        fi
        archive_partial "${shard}" random_seed_shards
      fi
      env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        CUDA_VISIBLE_DEVICES="${GPU_IDS[offset]}" \
        "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
          --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
          --task-name "${task}" --task-config demo_randomized \
          --episodes "${EPISODES}" \
          --candidate-start "${RANDOM_CANDIDATE_START}" \
          --max-candidates "${RANDOM_MAX_CANDIDATES}" \
          --instruction-seed "${SEED}" --output "${shard}" \
          >"${log}" 2>&1 &
      pids+=("$!")
      launched_tasks+=("${task}")
    done
    local failed=0 index
    for index in "${!pids[@]}"; do
      if ! wait "${pids[index]}"; then
        failed=1
        task="${launched_tasks[index]}"
        echo "[scaleup15-epoch5:error] randomized seed selection failed task=${task}" >&2
        tail -n 160 "${EVAL_ROOT}/logs/random_seed_select_${task}.log" >&2 || true
      fi
    done
    (( failed == 0 )) || fail "one or more randomized seed selectors failed"
  done

  local -a merge_args=()
  for task in "${TASKS[@]}"; do
    seed_shard_is_complete "${RANDOM_SEED_ROOT}/${task}.json" "${task}" \
      || fail "invalid randomized seed shard: ${task}"
    merge_args+=(--shard "${RANDOM_SEED_ROOT}/${task}.json" --expected-task "${task}")
  done
  "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
    "${merge_args[@]}" --task-config demo_randomized \
    --episodes "${EPISODES}" --instruction-seed "${SEED}" \
    --output "${RANDOM_SEED_MANIFEST}" \
    >"${EVAL_ROOT}/logs/random_seed_manifest_merge.log" 2>&1
  validate_frozen_manifest "${RANDOM_SEED_MANIFEST}" demo_randomized \
    >"${RUN_ROOT}/logs/random_seed_manifest_audit.json"
}

prepare_robotwin_runtime
prepare_random_seed_manifest

audit_state_dir() {
  local state_dir="$1"
  local expected_step="$2"
  local output="$3"
  "${PYTHON_BIN}" - "${state_dir}" "${expected_step}" "${NUM_GPUS}" \
    "${STEP}" "${WARMUP_STEPS}" >"${output}" <<'PY'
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
    raise RuntimeError(f"Trainer step mismatch: {trainer}")
if int(trainer.get("epoch", -1)) < 0 or int(trainer.get("batch_in_epoch", -1)) < 0:
    raise RuntimeError(f"Dataloader resume position is missing: {trainer}")
model_subdir = state_dir / latest_path.read_text(encoding="utf-8").strip()
model_states = list(model_subdir.glob("mp_rank_*_model_states.pt"))
optimizer_states = list(model_subdir.glob("*_optim_states.pt"))
random_states = list(state_dir.glob("random_states_*.pkl"))
if len(model_states) != 1 or model_states[0].stat().st_size < 1_000_000_000:
    raise RuntimeError(f"Invalid DeepSpeed model state: {model_states}")
if len(optimizer_states) != world_size or any(p.stat().st_size < 100_000_000 for p in optimizer_states):
    raise RuntimeError(f"Expected {world_size} complete optimizer shards, found {len(optimizer_states)}")
if len(random_states) != world_size or any(p.stat().st_size <= 0 for p in random_states):
    raise RuntimeError(f"Expected {world_size} random-state shards, found {len(random_states)}")
scheduler = torch.load(scheduler_path, map_location="cpu", weights_only=False)
if int(scheduler.get("last_epoch", -1)) != expected_step:
    raise RuntimeError(f"Scheduler step mismatch: {scheduler.get('last_epoch')}")
inner = scheduler.get("_schedulers", [])
if not inner or int(inner[-1].get("T_max", -1)) != max_steps - warmup_steps:
    raise RuntimeError("Scheduler horizon differs from fixed epoch-5 training")
print(json.dumps({
    "status": "PASS",
    "state_dir": str(state_dir),
    "global_step": expected_step,
    "epoch": int(trainer["epoch"]),
    "batch_in_epoch": int(trainer["batch_in_epoch"]),
    "scheduler_last_epoch": int(scheduler["last_epoch"]),
    "scheduler_horizon_after_warmup": int(inner[-1]["T_max"]),
    "optimizer_state_files": len(optimizer_states),
    "random_state_files": len(random_states),
}, indent=2, sort_keys=True))
PY
}

resume_for_arm() {
  local run_dir="$1"
  local label="$2"
  local latest_state=""
  if [[ -d "${run_dir}/checkpoints/state" ]]; then
    latest_state="$(find "${run_dir}/checkpoints/state" -mindepth 1 -maxdepth 1 \
      -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  fi
  if [[ -z "${latest_state}" ]]; then
    echo "${BASE_CHECKPOINT}"
    return 0
  fi
  local state_step="${latest_state#step_}"
  state_step="$((10#${state_step}))"
  (( state_step <= STEP )) || fail "${label} state lies beyond target step: ${latest_state}"
  local state_dir="${run_dir}/checkpoints/state/${latest_state}"
  audit_state_dir "${state_dir}" "${state_step}" \
    "${RUN_ROOT}/logs/resume_state_audit_${label}_${latest_state}.json"
  echo "${state_dir}"
}

run_arm() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  shift 3
  local checkpoint="${run_dir}/checkpoints/weights/${STEP_TAG}.pt"
  local final_state="${run_dir}/checkpoints/state/${STEP_TAG}"
  local train_log="${RUN_ROOT}/logs/train_${label}.log"
  if [[ -s "${checkpoint}" ]]; then
    audit_state_dir "${final_state}" "${STEP}" \
      "${RUN_ROOT}/logs/final_state_audit_${label}.json"
    echo "[scaleup15-epoch5] reuse completed arm=${label}"
    return 0
  fi
  [[ "${MODE}" != "eval_only" ]] || fail "eval_only is missing ${checkpoint}"
  local resume_path
  resume_path="$(resume_for_arm "${run_dir}" "${label}")"
  if [[ -d "${resume_path}" && -s "${run_dir}/config.yaml" ]]; then
    local resume_tag archived_config
    resume_tag="$(basename "${resume_path}")"
    archived_config="${run_dir}/config.before_${resume_tag}.yaml"
    [[ -e "${archived_config}" ]] || cp -p "${run_dir}/config.yaml" "${archived_config}"
  fi
  echo "[scaleup15-epoch5] train arm=${label} resume=${resume_path}"
  (
    TASK="${task_config}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}" \
        "resume=${resume_path}" "output_dir=${run_dir}" "$@"
  ) >>"${train_log}" 2>&1 &
  local train_pid=$!
  while kill -0 "${train_pid}" 2>/dev/null; do
    sleep 60
    local progress
    progress="$(grep -oE "step=[0-9]+/${STEP}" "${train_log}" | tail -n 1 || true)"
    echo "[scaleup15-epoch5:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${label} ${progress:-initializing}"
  done
  local status=0
  wait "${train_pid}" || status=$?
  if (( status != 0 )); then
    tail -n 220 "${train_log}" >&2 || true
    fail "${label} training exited status=${status}; inspect ${train_log}"
  fi
  [[ -s "${checkpoint}" ]] || fail "${label} returned without ${checkpoint}"
  audit_state_dir "${final_state}" "${STEP}" \
    "${RUN_ROOT}/logs/final_state_audit_${label}.json"
}

if [[ "${MODE}" == "geoeffect_nomask_only" ]]; then
  run_arm geoeffect_nomask_imagewam \
    robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
    "${GEOEFFECT_NOMASK_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "geometric_effect_learning_rate=1.0e-4" \
    "wandb.name=${RUN_ID}-geoeffect-nomask"
  echo "[scaleup15-epoch5:done] standalone mask-free GeoEffect arm complete"
  exit 0
fi

if [[ "${MODE}" == "geoeffect_only" ]]; then
  run_arm geoeffect_imagewam robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "geometric_effect_learning_rate=1.0e-4" \
    "wandb.name=${RUN_ID}-geoeffect"
  echo "[scaleup15-epoch5:done] standalone GeoEffect arm complete"
  exit 0
fi

if [[ "${MODE}" != "eval_only" ]]; then
  run_arm imagewam robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}" \
    "wandb.name=${RUN_ID}-imagewam"
  run_arm mask_imagewam robotwin_flux2_klein_4b_mask_clean_imagewam "${MASK_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "wandb.name=${RUN_ID}-mask"
  run_arm geoeffect_imagewam robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
    "data.train.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "data.val.processor.mask_sidecar_dir=${MASK_ROOT}" \
    "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}" \
    "geometric_effect_learning_rate=1.0e-4" \
    "wandb.name=${RUN_ID}-geoeffect"
fi

for run_dir in "${IMAGE_RUN}" "${MASK_RUN}" "${GEOEFFECT_RUN}"; do
  [[ -s "${run_dir}/config.yaml" ]] || fail "missing completed training config: ${run_dir}/config.yaml"
  [[ -s "${run_dir}/checkpoints/weights/${STEP_TAG}.pt" ]] || fail "missing final checkpoint: ${run_dir}"
done

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_scaleup15_contract.py \
  --protocol "${PROTOCOL}" \
  --imagewam "${IMAGE_RUN}/config.yaml" \
  --mask "${MASK_RUN}/config.yaml" \
  --geoeffect "${GEOEFFECT_RUN}/config.yaml" \
  --sidecar-audit "${SIDECAR_AUDIT}" \
  --completed-run-root "${RUN_ROOT}" \
  --verify-large-input-hashes \
  --output "${RUN_ROOT}/training_contract.json" \
  >"${RUN_ROOT}/logs/training_contract.log"

if [[ "${MODE}" == "train_only" ]]; then
  echo "[scaleup15-epoch5:done] training and frozen-seed preparation complete"
  exit 0
fi

eval_output_is_complete() {
  local output_dir="$1"
  local phase="$2"
  local summary="${output_dir}/summary.json"
  local failed_tasks="${output_dir}/failed_tasks.txt"
  [[ -s "${summary}" && ! -s "${failed_tasks}" ]] || return 1
  local task states
  for task in "${TASKS[@]}"; do
    states="${output_dir}/${task}/episode_end_states.jsonl"
    [[ -s "${states}" ]] || return 1
    [[ "$(wc -l <"${states}")" -eq "${EPISODES}" ]] || return 1
  done
  "${PYTHON_BIN}" - "${summary}" "${phase}" <<'PY'
import json
import sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert value["phases"] == [sys.argv[2]]
assert len(value["per_task"]) == 15
PY
}

run_eval_arm() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local phase="$4"
  local gpu_ids="$5"
  local gpu_count="$6"
  local seed_manifest="$7"
  shift 7
  local output_name="closed_loop_${label}_${phase}_epoch5_v1"
  local output_dir="${RESULT_ROOT}/${output_name}"
  local summary="${output_dir}/summary.json"
  local log="${EVAL_ROOT}/logs/${output_name}.log"
  if eval_output_is_complete "${output_dir}" "${phase}"; then
    echo "[scaleup15-epoch5] reuse evaluation arm=${label} phase=${phase}"
    return 0
  fi
  if [[ -d "${output_dir}" ]]; then
    archive_partial "${output_dir}" "eval_${label}_${phase}"
  fi
  env \
    TASK="${task_config}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS="${gpu_count}" MAX_TASKS_PER_GPU=1 \
    PHASES="[${phase}]" EVAL_NUM_EPISODES="${EPISODES}" \
    ACTION_HORIZON=16 REPLAN_STEPS=16 \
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
  eval_output_is_complete "${output_dir}" "${phase}" \
    || fail "incomplete evaluation arm=${label} phase=${phase}; inspect ${log}"
  [[ -s "${summary}" ]] || fail "evaluation returned without ${summary}"
}

run_eval_phase() {
  local phase="$1"
  local seed_manifest="$2"
  echo "[scaleup15-epoch5] evaluate phase=${phase}, 300 exact episodes per arm"
  run_eval_arm imagewam robotwin_flux2_klein_4b_matched_clean_imagewam \
    "${IMAGE_RUN}" "${phase}" \
    "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]}]" 3 "${seed_manifest}" & local p0=$!
  run_eval_arm mask_imagewam robotwin_flux2_klein_4b_mask_clean_imagewam \
    "${MASK_RUN}" "${phase}" \
    "[${GPU_IDS[3]},${GPU_IDS[4]}]" 2 "${seed_manifest}" & local p1=$!
  run_eval_arm geoeffect_imagewam robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam \
    "${GEOEFFECT_RUN}" "${phase}" \
    "[${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" 3 "${seed_manifest}" \
    "model.geometric_effect.enabled=false" & local p2=$!

  while kill -0 "${p0}" 2>/dev/null || kill -0 "${p1}" 2>/dev/null || kill -0 "${p2}" 2>/dev/null; do
    sleep 60
    local completed=0 arm task states
    for arm in imagewam mask_imagewam geoeffect_imagewam; do
      for task in "${TASKS[@]}"; do
        states="${RESULT_ROOT}/closed_loop_${arm}_${phase}_epoch5_v1/${task}/episode_end_states.jsonl"
        [[ -s "${states}" ]] && completed=$((completed + 1))
      done
    done
    echo "[scaleup15-epoch5:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) eval_phase=${phase} completed_task_arms=${completed}/45"
  done
  local failed=0
  wait "${p0}" || failed=1
  wait "${p1}" || failed=1
  wait "${p2}" || failed=1
  (( failed == 0 )) || fail "one or more ${phase} evaluation arms failed"
}

run_eval_phase clean "${CLEAN_SEED_MANIFEST}"
run_eval_phase random "${RANDOM_SEED_MANIFEST}"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_scaleup15_threeway.py \
  --protocol "${PROTOCOL}" \
  --training-contract "${RUN_ROOT}/training_contract.json" \
  --clean-seed-manifest "${CLEAN_SEED_MANIFEST}" \
  --random-seed-manifest "${RANDOM_SEED_MANIFEST}" \
  --imagewam-clean "${RESULT_ROOT}/closed_loop_imagewam_clean_epoch5_v1/summary.json" \
  --mask-clean "${RESULT_ROOT}/closed_loop_mask_imagewam_clean_epoch5_v1/summary.json" \
  --geoeffect-clean "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_clean_epoch5_v1/summary.json" \
  --imagewam-random "${RESULT_ROOT}/closed_loop_imagewam_random_epoch5_v1/summary.json" \
  --mask-random "${RESULT_ROOT}/closed_loop_mask_imagewam_random_epoch5_v1/summary.json" \
  --geoeffect-random "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_random_epoch5_v1/summary.json" \
  --output "${COMPARISON}" \
  >"${RUN_ROOT}/logs/threeway_comparison.log"

echo "[scaleup15-epoch5:done] run=${RUN_ROOT}"
echo "[scaleup15-epoch5:done] comparison=${COMPARISON}"
