#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


NUM_GPUS="${NUM_GPUS:-8}"
ARM="${ROBOTWIN_FULL50_ARM:-geoeffect_imagewam}"
INITIALIZATION="${ROBOTWIN_FULL50_INITIALIZATION:-release_adaptation}"
PREFLIGHT_ONLY="${ROBOTWIN_FULL50_PREFLIGHT_ONLY:-false}"
ZERO_STAGE="${ZERO_STAGE:-1}"
SEED=42

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${DATA_ROOT}/robotwin_unified"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_PROMPT_MANIFEST="${PREP_ROOT}/qwen_prompts_clean_len512.json"
MASK_ROOT="${ROBOTWIN_FULL50_MASK_ROOT:-${PREP_ROOT}/robotwin_target_masks_geoeffect_full50_clean_v1}"
GEOMETRY_ROOT="${ROBOTWIN_FULL50_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoeffect_full50_clean_v1}"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
RELEASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
QWEN_MODEL="${MODEL_ROOT}/qwen/Qwen3-4B"
OFFICIAL_CONFIG="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/config.yaml"

PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json"
SIDECAR_AUDIT="${ROBOTWIN_FULL50_SIDECAR_AUDIT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/full50_sidecars_v1/sidecar_audit.json}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
TASK_INDEX_CSV="$(seq -s, 0 49)"

fail() {
  echo "[robotwin-full50:error] $*" >&2
  exit 2
}

case "${ARM}" in
  imagewam|mask_imagewam|geoeffect_imagewam) ;;
  *) fail "ROBOTWIN_FULL50_ARM must be imagewam, mask_imagewam, or geoeffect_imagewam" ;;
esac
case "${INITIALIZATION}" in
  release_adaptation|foundation_matched) ;;
  *) fail "ROBOTWIN_FULL50_INITIALIZATION must be release_adaptation or foundation_matched" ;;
esac
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "ROBOTWIN_FULL50_PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the frozen full-50 contract requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" "${DATASET_ROOT}/meta/info.json" "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" "${ACTION_INIT}" "${QWEN_MODEL}/config.json" \
  "${OFFICIAL_CONFIG}" "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

if [[ "${INITIALIZATION}" == "release_adaptation" ]]; then
  [[ -s "${RELEASE_CHECKPOINT}" ]] || fail "missing released ImageWAM checkpoint: ${RELEASE_CHECKPOINT}"
  RUN_ID="robotwin-geoeffect-full50-release-epoch5-seed42-r1"
  OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_full50_release"
  FINAL_STEP=6440
  STEPS_PER_EPOCH=1288
  WARMUP_STEPS=322
  VAL_PROPORTION=0.1
  INITIAL_RESUME="${RELEASE_CHECKPOINT}"
else
  RUN_ID="robotwin-geoeffect-full50-foundation-epoch5-seed42-r1"
  OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_full50_foundation"
  FINAL_STEP=7100
  STEPS_PER_EPOCH=1420
  WARMUP_STEPS=null
  VAL_PROPORTION=0.01
  INITIAL_RESUME=null
fi

RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
RUN_DIR="${RUN_ROOT}/${ARM}"
LOG_ROOT="${RUN_ROOT}/logs"
mkdir -p "${RUN_DIR}" "${LOG_ROOT}"
exec {LOCK_FD}>"${RUN_DIR}/.full50.lock"
flock -n "${LOCK_FD}" || fail "another full-50 ${ARM}/${INITIALIZATION} process is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export WANDB_DISABLED=true

COMMON_OVERRIDES=(
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${QWEN_MODEL}"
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
  "data.train.val_set_proportion=${VAL_PROPORTION}"
  "data.val.val_set_proportion=${VAL_PROPORTION}"
  "++data.train.val_split_level=episode"
  "++data.val.val_split_level=episode"
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "lr_scheduler_type=cosine"
  "warmup_steps=${WARMUP_STEPS}"
  "num_epochs=5"
  "stop_after_steps=null"
  "weight_decay=1.0e-2"
  "mixed_precision=bf16"
  "seed=${SEED}"
  "max_grad_norm=1.0"
  "save_every=${STEPS_PER_EPOCH}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "rank_timer_every=50"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
  "target_component_resume=null"
  "output_dir=${RUN_DIR}"
  "wandb.name=${RUN_ID}-${ARM}"
)

if [[ "${INITIALIZATION}" == "release_adaptation" ]]; then
  COMMON_OVERRIDES+=(
    "learning_rate=5.0e-5"
    "action_learning_rate=5.0e-5"
    "video_learning_rate=1.0e-5"
    "proprio_learning_rate=5.0e-5"
    "max_steps=${FINAL_STEP}"
    "data.train.video_augmentation.random_resized_crop=null"
    "data.train.video_augmentation.rotate=null"
  )
else
  COMMON_OVERRIDES+=(
    "learning_rate=1.0e-4"
    "action_learning_rate=null"
    "video_learning_rate=null"
    "proprio_learning_rate=null"
    "max_steps=null"
    "++data.train.video_augmentation.geometry_consistent_spatial=true"
    "data.train.video_augmentation.random_resized_crop={scale:[0.95,1.0],ratio:preserve}"
    "data.train.video_augmentation.rotate=null"
  )
fi

case "${ARM}" in
  imagewam)
    if [[ "${INITIALIZATION}" == "foundation_matched" ]]; then
      TASK_CONFIG=robotwin_flux2_klein_4b_from_init_full50_imagewam
    else
      TASK_CONFIG=robotwin_flux2_klein_4b_matched_clean_imagewam
    fi
    ARM_OVERRIDES=()
    ;;
  mask_imagewam)
    TASK_CONFIG=robotwin_flux2_klein_4b_mask_clean_imagewam
    ARM_OVERRIDES=(
      "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
      "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
    )
    ;;
  geoeffect_imagewam)
    if [[ "${INITIALIZATION}" == "foundation_matched" ]]; then
      TASK_CONFIG=robotwin_flux2_klein_4b_mask_geoeffect_from_init_full50_imagewam
    else
      TASK_CONFIG=robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam
    fi
    ARM_OVERRIDES=(
      "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
      "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
      "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
      "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
      "geometric_effect_learning_rate=1.0e-4"
    )
    ;;
esac

PREFLIGHT_CONFIG="${RUN_DIR}.preflight.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" "${ARM_OVERRIDES[@]}" \
  "resume=${INITIAL_RESUME}" >"${PREFLIGHT_CONFIG}"

MATCHED_CONTROL_CONFIG=""
if [[ "${ARM}" != "imagewam" ]]; then
  if [[ "${INITIALIZATION}" == "foundation_matched" ]]; then
    CONTROL_TASK_CONFIG=robotwin_flux2_klein_4b_from_init_full50_imagewam
  else
    CONTROL_TASK_CONFIG=robotwin_flux2_klein_4b_matched_clean_imagewam
  fi
  MATCHED_CONTROL_CONFIG="${RUN_ROOT}/imagewam.matched_control.preflight.yaml"
  "${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
    "task=${CONTROL_TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" \
    "output_dir=${RUN_ROOT}/imagewam" "wandb.name=${RUN_ID}-imagewam" \
    "resume=${INITIAL_RESUME}" >"${MATCHED_CONTROL_CONFIG}"
fi

AUDIT_ARGS=(
  --protocol "${PROTOCOL}"
  --config "${PREFLIGHT_CONFIG}"
  --official-config "${OFFICIAL_CONFIG}"
  --arm "${ARM}"
  --initialization "${INITIALIZATION}"
  --sidecar-audit "${SIDECAR_AUDIT}"
  --output "${RUN_DIR}/training_contract.json"
)
if [[ -n "${MATCHED_CONTROL_CONFIG}" ]]; then
  AUDIT_ARGS+=(--matched-control-config "${MATCHED_CONTROL_CONFIG}")
fi
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  AUDIT_ARGS+=(--allow-pending-sidecar)
fi
"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_full50_contract.py \
  "${AUDIT_ARGS[@]}" >"${LOG_ROOT}/contract_${INITIALIZATION}_${ARM}.log"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[robotwin-full50:preflight] PASS arm=${ARM} initialization=${INITIALIZATION} sidecars_may_be_pending=true"
  exit 0
fi

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 --hidden-dim 7680 --validate-payloads 16 \
  >"${LOG_ROOT}/qwen_cache_audit.json"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 120 * 1024 * 1024 )) \
  || fail "training requires at least 120 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

FINAL_TAG="$(printf 'step_%06d' "${FINAL_STEP}")"
FINAL_WEIGHTS="${RUN_DIR}/checkpoints/weights/${FINAL_TAG}.pt"
if [[ -s "${FINAL_WEIGHTS}" ]]; then
  echo "[robotwin-full50:done] reuse completed arm=${ARM} initialization=${INITIALIZATION} weights=${FINAL_WEIGHTS}"
  exit 0
fi

RESUME_PATH="${INITIAL_RESUME}"
if [[ -d "${RUN_DIR}/checkpoints/state" ]]; then
  LATEST_STATE="$(find "${RUN_DIR}/checkpoints/state" -mindepth 1 -maxdepth 1 \
    -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  if [[ -n "${LATEST_STATE}" ]]; then
    STATE_STEP="$((10#${LATEST_STATE#step_}))"
    (( STATE_STEP < FINAL_STEP )) || fail "latest state ${LATEST_STATE} is not below final step ${FINAL_STEP}"
    [[ -s "${RUN_DIR}/checkpoints/state/${LATEST_STATE}/trainer_state.json" ]] \
      || fail "incomplete resume state: ${LATEST_STATE}"
    RESUME_PATH="${RUN_DIR}/checkpoints/state/${LATEST_STATE}"
  fi
fi

TRAIN_LOG="${LOG_ROOT}/train_${INITIALIZATION}_${ARM}.log"
echo "[robotwin-full50] train arm=${ARM} initialization=${INITIALIZATION} resume=${RESUME_PATH} target_step=${FINAL_STEP} log=${TRAIN_LOG}"
(
  TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "${COMMON_OVERRIDES[@]}" "${ARM_OVERRIDES[@]}" "resume=${RESUME_PATH}"
) >>"${TRAIN_LOG}" 2>&1 &
TRAIN_PID=$!

while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep 60
  PROGRESS="$(grep -oE "step=[0-9]+/${FINAL_STEP}" "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[robotwin-full50:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${ARM} ${PROGRESS:-initializing}"
done
STATUS=0
wait "${TRAIN_PID}" || STATUS=$?
if (( STATUS != 0 )); then
  tail -n 240 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${STATUS}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_WEIGHTS}" ]] || fail "training returned without final weights: ${FINAL_WEIGHTS}"

"${PYTHON_BIN}" - "${RUN_DIR}" "${ARM}" "${INITIALIZATION}" "${FINAL_STEP}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

run_dir = Path(sys.argv[1]).resolve()
arm, initialization, step = sys.argv[2], sys.argv[3], int(sys.argv[4])
tag = f"step_{step:06d}"
payload = {
    "format": "robotwin_geoeffect_full50_completion_v1",
    "status": "PASS",
    "completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "arm": arm,
    "initialization": initialization,
    "global_step": step,
    "weights": str(run_dir / "checkpoints" / "weights" / f"{tag}.pt"),
    "tasks": 50,
    "clean_episodes_per_task": 50,
    "data_epochs": 5,
}
path = run_dir / "completion.json"
temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY

echo "[robotwin-full50:done] arm=${ARM} initialization=${INITIALIZATION} weights=${FINAL_WEIGHTS}"
