#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


NUM_GPUS="${NUM_GPUS:-8}"
ARM="${ROBOTWIN_FROM_INIT_ARM:-geoeffect}"
PREFLIGHT_ONLY="${ROBOTWIN_FROM_INIT_PREFLIGHT_ONLY:-false}"
ZERO_STAGE="${ZERO_STAGE:-1}"
SEED=42
FINAL_STEP=30000
STEPS_PER_EPOCH=514
SAVE_EVERY=5000

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${DATA_ROOT}/robotwin_unified"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_PROMPT_MANIFEST="${PREP_ROOT}/qwen_prompts_clean_len512.json"
MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
QWEN_MODEL="${MODEL_ROOT}/qwen/Qwen3-4B"
OFFICIAL_CONFIG="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/config.yaml"
SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
SIDECAR_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_sidecars_resolved_v2.json"

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
RUN_ID="robotwin-fourway-from-init-scaleup15-s30000-seed42-r1"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_fourway_from_init_scaleup15_30k"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
CONTROL_RUN="${RUN_ROOT}/imagewam"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"
SELFWAM_RUN="${RUN_ROOT}/selfwam_style_imagewam"
LOG_ROOT="${RUN_ROOT}/logs"
ARM_PREFLIGHT_ROOT="${RUN_ROOT}/preflight/${ARM}"
ARM_LOG_ROOT="${LOG_ROOT}/${ARM}"

TASK_INDICES="0,1,3,6,8,17,19,25,26,28,35,37,41,44,46"

mkdir -p "${ARM_PREFLIGHT_ROOT}" "${ARM_LOG_ROOT}"
LAUNCHER_LOG="${ARM_LOG_ROOT}/launcher.log"

log_stage() {
  local message="$*"
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${message}" \
    | tee -a "${LAUNCHER_LOG}"
}

record_launcher_failure() {
  local status="$1"
  local line="$2"
  local command="$3"
  printf '[%s] status=%s line=%s command=%q\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${status}" "${line}" "${command}" \
    >>"${LAUNCHER_LOG}"
}

trap 'record_launcher_failure "$?" "$LINENO" "$BASH_COMMAND"' ERR

log_stage "entry arm=${ARM} preflight_only=${PREFLIGHT_ONLY} num_gpus=${NUM_GPUS} host=$(hostname) uid=$(id -u)"

fail() {
  local message="$*"
  echo "[geoeffect-from-init:error] ${message}" >&2
  printf '[%s] explicit_failure=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${message}" >>"${LAUNCHER_LOG}"
  exit 2
}

case "${ARM}" in
  geoeffect|imagewam|mask_imagewam|selfwam_style) ;;
  *) fail "ROBOTWIN_FROM_INIT_ARM must be geoeffect, imagewam, mask_imagewam, or selfwam_style" ;;
esac
case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "ROBOTWIN_FROM_INIT_PREFLIGHT_ONLY must be true or false" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this contract requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${DATASET_ROOT}/meta/info.json" \
  "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" \
  "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" \
  "${ACTION_INIT}" \
  "${QWEN_MODEL}/config.json" \
  "${OFFICIAL_CONFIG}" \
  "${SIDECAR_AUDIT}" \
  "${SIDECAR_PROTOCOL}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

mkdir -p "${CONTROL_RUN}" "${MASK_RUN}" "${GEOEFFECT_RUN}" "${SELFWAM_RUN}"
exec {LOCK_FD}>"${RUN_ROOT}/.${ARM}.lock"
flock -n "${LOCK_FD}" || fail "another ${ARM} from-init process is active"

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
  "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDICES}]}"
  "++data.val.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDICES}]}"
  "data.train.val_set_proportion=0.01"
  "data.val.val_set_proportion=0.01"
  "++data.train.val_split_level=episode"
  "++data.val.val_split_level=episode"
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "learning_rate=1.0e-4"
  "action_learning_rate=null"
  "video_learning_rate=null"
  "proprio_learning_rate=null"
  "lr_scheduler_type=cosine"
  "warmup_steps=null"
  "num_epochs=100"
  "max_steps=${FINAL_STEP}"
  "stop_after_steps=null"
  "weight_decay=1.0e-2"
  "mixed_precision=bf16"
  "seed=${SEED}"
  "max_grad_norm=1.0"
  "save_every=${SAVE_EVERY}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "rank_timer_every=50"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
  "target_component_resume=null"
)

CONTROL_OVERRIDES=(
  "output_dir=${CONTROL_RUN}"
  "wandb.name=${RUN_ID}-imagewam"
)
MASK_OVERRIDES=(
  "output_dir=${MASK_RUN}"
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
  "wandb.name=${RUN_ID}-mask-imagewam"
)
GEOEFFECT_OVERRIDES=(
  "output_dir=${GEOEFFECT_RUN}"
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "geometric_effect_learning_rate=1.0e-4"
  "wandb.name=${RUN_ID}-geoeffect"
)
SELFWAM_OVERRIDES=(
  "output_dir=${SELFWAM_RUN}"
  "wandb.name=${RUN_ID}-selfwam-style"
)

CONTROL_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/imagewam.from_init.preflight.yaml"
MASK_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/mask_imagewam.from_init.preflight.yaml"
GEOEFFECT_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/geoeffect.from_init.preflight.yaml"
SELFWAM_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/selfwam_style.from_init.preflight.yaml"

"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_from_init_scaleup15_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${CONTROL_OVERRIDES[@]}" "resume=null" \
  >"${CONTROL_PREFLIGHT}"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_mask_from_init_scaleup15_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${MASK_OVERRIDES[@]}" "resume=null" \
  >"${MASK_PREFLIGHT}"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_mask_geoeffect_from_init_scaleup15_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${GEOEFFECT_OVERRIDES[@]}" "resume=null" \
  >"${GEOEFFECT_PREFLIGHT}"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_selfwam_style_from_init_scaleup15_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${SELFWAM_OVERRIDES[@]}" "resume=null" \
  >"${SELFWAM_PREFLIGHT}"

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_from_init_contract.py \
  --official-config "${OFFICIAL_CONFIG}" \
  --control-config "${CONTROL_PREFLIGHT}" \
  --mask-config "${MASK_PREFLIGHT}" \
  --geoeffect-config "${GEOEFFECT_PREFLIGHT}" \
  --selfwam-config "${SELFWAM_PREFLIGHT}" \
  --sidecar-audit "${SIDECAR_AUDIT}" \
  --output "${ARM_PREFLIGHT_ROOT}/from_init_contract.json" \
  >"${ARM_LOG_ROOT}/from_init_contract.log"
log_stage "contract_audit=PASS"

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
  scripts/analysis/audit_robotwin_fixed_epoch_budget.py \
    --protocol "${SIDECAR_PROTOCOL}" \
    --dataset-root "${DATASET_ROOT}" \
    --seed "${SEED}" --val-proportion 0.01 \
    --global-batch 384 --data-epochs 5 \
    --output "${ARM_PREFLIGHT_ROOT}/fixed_epoch_budget.json" \
    >"${ARM_LOG_ROOT}/fixed_epoch_budget.log"

"${PYTHON_BIN}" - "${ARM_PREFLIGHT_ROOT}/fixed_epoch_budget.json" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert value["status"] == "PASS"
assert value["split"]["train_episodes"] == 742
assert value["split"]["val_episodes"] == 8
assert value["budget"] == {
    "train_windows": 197134,
    "val_windows": 2019,
    "effective_global_batch": 384,
    "optimizer_steps_per_epoch": 514,
    "data_epochs": 5,
    "total_optimizer_steps": 2570,
    "checkpoint_steps": [514, 1028, 1542, 2056, 2570],
    "warmup_fraction": 0.05,
    "warmup_steps": 128,
}
PY
log_stage "dataset_exposure_audit=PASS steps_per_epoch=${STEPS_PER_EPOCH} target_steps=${FINAL_STEP} approx_epochs=58.37"

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" \
  --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 --hidden-dim 7680 --validate-payloads 16 \
  >"${ARM_LOG_ROOT}/qwen_cache_audit.json"
log_stage "qwen_cache_audit=PASS"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 120 * 1024 * 1024 )) \
  || fail "training requires at least 120 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
log_stage "disk_audit=PASS free_gib=$((AVAILABLE_KIB / 1024 / 1024))"

echo "[geoeffect-from-init:preflight] PASS arm=${ARM} init=FLUX2+ActionDiT resume=null steps=${FINAL_STEP}"
echo "[geoeffect-from-init:preflight] contract=${ARM_PREFLIGHT_ROOT}/from_init_contract.json"
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  exit 0
fi

case "${ARM}" in
  imagewam)
    TASK_CONFIG="robotwin_flux2_klein_4b_from_init_scaleup15_imagewam"
    RUN_DIR="${CONTROL_RUN}"
    ARM_OVERRIDES=("${CONTROL_OVERRIDES[@]}")
    ;;
  mask_imagewam)
    TASK_CONFIG="robotwin_flux2_klein_4b_mask_from_init_scaleup15_imagewam"
    RUN_DIR="${MASK_RUN}"
    ARM_OVERRIDES=("${MASK_OVERRIDES[@]}")
    ;;
  geoeffect)
    TASK_CONFIG="robotwin_flux2_klein_4b_mask_geoeffect_from_init_scaleup15_imagewam"
    RUN_DIR="${GEOEFFECT_RUN}"
    ARM_OVERRIDES=("${GEOEFFECT_OVERRIDES[@]}")
    ;;
  selfwam_style)
    TASK_CONFIG="robotwin_flux2_klein_4b_selfwam_style_from_init_scaleup15_imagewam"
    RUN_DIR="${SELFWAM_RUN}"
    ARM_OVERRIDES=("${SELFWAM_OVERRIDES[@]}")
    ;;
esac

FINAL_TAG="$(printf 'step_%06d' "${FINAL_STEP}")"
FINAL_WEIGHTS="${RUN_DIR}/checkpoints/weights/${FINAL_TAG}.pt"
if [[ -s "${FINAL_WEIGHTS}" ]]; then
  echo "[geoeffect-from-init:done] reuse completed arm=${ARM} weights=${FINAL_WEIGHTS}"
  exit 0
fi

RESUME_PATH="null"
if [[ -d "${RUN_DIR}/checkpoints/state" ]]; then
  LATEST_STATE="$(find "${RUN_DIR}/checkpoints/state" -mindepth 1 -maxdepth 1 \
    -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  if [[ -n "${LATEST_STATE}" ]]; then
    STATE_STEP="$((10#${LATEST_STATE#step_}))"
    (( STATE_STEP < FINAL_STEP )) \
      || fail "latest state ${LATEST_STATE} is not below final step ${FINAL_STEP}"
    [[ -s "${RUN_DIR}/checkpoints/state/${LATEST_STATE}/trainer_state.json" ]] \
      || fail "incomplete resume state: ${LATEST_STATE}"
    RESUME_PATH="${RUN_DIR}/checkpoints/state/${LATEST_STATE}"
  fi
fi

TRAIN_LOG="${ARM_LOG_ROOT}/train.log"
echo "[geoeffect-from-init] train arm=${ARM} resume=${RESUME_PATH} log=${TRAIN_LOG}"
log_stage "training_launch arm=${ARM} resume=${RESUME_PATH} log=${TRAIN_LOG}"
(
  TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "${COMMON_OVERRIDES[@]}" "${ARM_OVERRIDES[@]}" \
      "resume=${RESUME_PATH}"
) >>"${TRAIN_LOG}" 2>&1 &
TRAIN_PID=$!

while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep 60
  PROGRESS="$(grep -oE "step=[0-9]+/${FINAL_STEP}" "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[geoeffect-from-init:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${ARM} ${PROGRESS:-initializing}"
done
STATUS=0
wait "${TRAIN_PID}" || STATUS=$?
if (( STATUS != 0 )); then
  tail -n 240 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${STATUS}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_WEIGHTS}" ]] \
  || fail "training returned without final weights: ${FINAL_WEIGHTS}"
[[ -s "${RUN_DIR}/checkpoints/state/${FINAL_TAG}/trainer_state.json" ]] \
  || fail "training returned without final resumable state"

"${PYTHON_BIN}" - "${RUN_DIR}" "${ARM}" "${FINAL_STEP}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

run_dir = Path(sys.argv[1]).resolve()
arm = sys.argv[2]
step = int(sys.argv[3])
tag = f"step_{step:06d}"
trainer = json.loads(
    (run_dir / "checkpoints" / "state" / tag / "trainer_state.json").read_text(
        encoding="utf-8"
    )
)
assert int(trainer["global_step"]) == step
payload = {
    "format": "robotwin_geoeffect_from_init_completion_v1",
    "status": "PASS",
    "completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "arm": arm,
    "run_dir": str(run_dir),
    "global_step": step,
    "weights": str(run_dir / "checkpoints" / "weights" / f"{tag}.pt"),
    "initialization": "FLUX2_base_plus_RoboTwin_ActionDiT_init",
    "released_imagewam_policy_loaded": False,
}
path = run_dir / "completion.json"
temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY

echo "[geoeffect-from-init:done] arm=${ARM} weights=${FINAL_WEIGHTS}"
