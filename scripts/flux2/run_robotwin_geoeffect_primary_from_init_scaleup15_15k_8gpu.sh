#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
ARM="${ROBOTWIN_GEOEFFECT_PRIMARY_ARM:-geoeffect}"
PREFLIGHT_ONLY="${ROBOTWIN_GEOEFFECT_PRIMARY_PREFLIGHT_ONLY:-false}"
ZERO_STAGE="${ZERO_STAGE:-1}"
SEED=42
FINAL_STEP=15000
STEPS_PER_EPOCH=514
SAVE_EVERY=2500

DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
SHARED_DATASET_ROOT="${DATA_ROOT}/robotwin_unified"
PREP_ROOT="${DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
SHARED_QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_PROMPT_MANIFEST="${PREP_ROOT}/qwen_prompts_clean_len512.json"
SHARED_MASK_ROOT="${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
SHARED_GEOMETRY_ROOT="${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
QWEN_MODEL="${MODEL_ROOT}/qwen/Qwen3-4B"
OFFICIAL_CONFIG="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/config.yaml"
SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
SIDECAR_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_sidecars_resolved_v2.json"

PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
RUN_ID="${ROBOTWIN_GEOEFFECT_PRIMARY_RUN_ID:-robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r1}"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_primary_from_init_scaleup15_15k"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
BASELINE_RUN="${RUN_ROOT}/imagewam"
METHOD_RUN="${RUN_ROOT}/geoeffect_imagewam"
ARM_PREFLIGHT_ROOT="${RUN_ROOT}/preflight/${ARM}"
ARM_LOG_ROOT="${RUN_ROOT}/logs/${ARM}"
TASK_INDICES="0,1,3,6,8,17,19,25,26,28,35,37,41,44,46"
LOCAL_STAGE_ROOT="${ROBOTWIN_LOCAL_STAGE_ROOT:-/tmp/imagewam-robotwin-scaleup15-resolved-v2}"

DATASET_ROOT="${SHARED_DATASET_ROOT}"
QWEN_CACHE_DIR="${SHARED_QWEN_CACHE_DIR}"
MASK_ROOT="${SHARED_MASK_ROOT}"
GEOMETRY_ROOT="${SHARED_GEOMETRY_ROOT}"

mkdir -p "${ARM_PREFLIGHT_ROOT}" "${ARM_LOG_ROOT}"
LAUNCHER_LOG="${ARM_LOG_ROOT}/launcher.log"

log_stage() {
  printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" \
    | tee -a "${LAUNCHER_LOG}"
}

fail() {
  local message="$*"
  printf '[geoeffect-primary:error] %s\n' "${message}" >&2
  printf '[%s] explicit_failure=%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${message}" >>"${LAUNCHER_LOG}"
  exit 2
}

record_failure() {
  printf '[%s] status=%s line=%s command=%q\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$3" \
    >>"${LAUNCHER_LOG}"
}
trap 'record_failure "$?" "$LINENO" "$BASH_COMMAND"' ERR

case "${ARM}" in imagewam|geoeffect) ;; *) fail "arm must be imagewam or geoeffect" ;; esac
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "preflight flag must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the primary contract requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${SHARED_DATASET_ROOT}/meta/info.json" "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" "${SHARED_MASK_ROOT}/manifest.json" \
  "${SHARED_GEOMETRY_ROOT}/manifest.json" "${ACTION_INIT}" \
  "${QWEN_MODEL}/config.json" "${OFFICIAL_CONFIG}" \
  "${SIDECAR_AUDIT}" "${SIDECAR_PROTOCOL}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${SHARED_QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${SHARED_QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

mkdir -p "${BASELINE_RUN}" "${METHOD_RUN}"
exec {LOCK_FD}>"${RUN_ROOT}/.${ARM}.lock"
flock -n "${LOCK_FD}" || fail "another ${ARM} primary run is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export WANDB_DISABLED=true

STAGE_ARGS=(
  "--dataset-source" "${SHARED_DATASET_ROOT}"
  "--stage-root" "${LOCAL_STAGE_ROOT}"
  "--dataset-label" "robotwin_unified"
  "--task-indices" "${TASK_INDICES}"
  "--period" "550"
  "--keep-first" "50"
  "--copy-tree" "qwen_cache=${SHARED_QWEN_CACHE_DIR}"
  "--workers" "8"
)
if [[ "${ARM}" == "geoeffect" ]]; then
  STAGE_ARGS+=(
    "--copy-tree" "mask_sidecar=${SHARED_MASK_ROOT}"
    "--copy-tree" "geometry_sidecar=${SHARED_GEOMETRY_ROOT}"
  )
fi
log_stage "local_stage_start root=${LOCAL_STAGE_ROOT} arm=${ARM}"
"${PYTHON_BIN}" scripts/data/stage_lerobot_v3_subset.py "${STAGE_ARGS[@]}" \
  >"${ARM_PREFLIGHT_ROOT}/local_stage.json" \
  2> >(tee -a "${ARM_LOG_ROOT}/local_stage.log" >&2)

DATASET_ROOT="${LOCAL_STAGE_ROOT}/robotwin_unified"
QWEN_CACHE_DIR="${LOCAL_STAGE_ROOT}/qwen_cache"
if [[ "${ARM}" == "geoeffect" ]]; then
  MASK_ROOT="${LOCAL_STAGE_ROOT}/mask_sidecar"
  GEOMETRY_ROOT="${LOCAL_STAGE_ROOT}/geometry_sidecar"
fi
for path in \
  "${DATASET_ROOT}/meta/info.json" "${QWEN_CACHE_DIR}" \
  "${MASK_ROOT}/manifest.json" "${GEOMETRY_ROOT}/manifest.json"; do
  [[ -e "${path}" ]] || fail "local stage did not produce required input: ${path}"
done
log_stage "local_stage=PASS dataset=${DATASET_ROOT} qwen=${QWEN_CACHE_DIR}"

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
  "batch_size=8"
  "gradient_accumulation_steps=6"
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

BASELINE_OVERRIDES=(
  "output_dir=${BASELINE_RUN}"
  "wandb.name=${RUN_ID}-imagewam"
)
METHOD_OVERRIDES=(
  "output_dir=${METHOD_RUN}"
  "data.train.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "data.val.processor.mask_sidecar_dir=${MASK_ROOT}"
  "data.val.processor.geometry_sidecar_dir=${GEOMETRY_ROOT}"
  "geometric_effect_learning_rate=1.0e-4"
  "wandb.name=${RUN_ID}-geoeffect"
)

BASELINE_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/imagewam.preflight.yaml"
METHOD_PREFLIGHT="${ARM_PREFLIGHT_ROOT}/geoeffect.preflight.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_from_init_scaleup15_s15000_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${BASELINE_OVERRIDES[@]}" "resume=null" \
  >"${BASELINE_PREFLIGHT}"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=robotwin_flux2_klein_4b_geoeffect_from_init_scaleup15_s15000_imagewam" \
  "${COMMON_OVERRIDES[@]}" "${METHOD_OVERRIDES[@]}" "resume=null" \
  >"${METHOD_PREFLIGHT}"

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoeffect_primary_from_init_contract.py \
  --official-config "${OFFICIAL_CONFIG}" \
  --baseline-config "${BASELINE_PREFLIGHT}" \
  --method-config "${METHOD_PREFLIGHT}" \
  --sidecar-audit "${SIDECAR_AUDIT}" \
  --output "${ARM_PREFLIGHT_ROOT}/training_contract.json" \
  >"${ARM_LOG_ROOT}/training_contract.log"
log_stage "training_contract=PASS mask_prediction=false effect=2D+3D"

PYTHONPATH="${REPO_ROOT}" "${PYTHON_BIN}" \
  scripts/analysis/audit_robotwin_fixed_epoch_budget.py \
    --protocol "${SIDECAR_PROTOCOL}" --dataset-root "${DATASET_ROOT}" \
    --seed "${SEED}" --val-proportion 0.01 --global-batch 384 \
    --data-epochs 5 --output "${ARM_PREFLIGHT_ROOT}/dataset_exposure.json" \
    >"${ARM_LOG_ROOT}/dataset_exposure.log"
"${PYTHON_BIN}" - "${ARM_PREFLIGHT_ROOT}/dataset_exposure.json" <<'PY'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert value["status"] == "PASS"
assert value["split"]["train_episodes"] == 742
assert value["split"]["val_episodes"] == 8
assert value["budget"]["train_windows"] == 197134
assert value["budget"]["optimizer_steps_per_epoch"] == 514
PY
log_stage "dataset_exposure=PASS steps_per_epoch=${STEPS_PER_EPOCH} target_steps=${FINAL_STEP} approx_epochs=29.18"

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 --hidden-dim 7680 --validate-payloads 16 \
  >"${ARM_LOG_ROOT}/qwen_cache_audit.json"
log_stage "qwen_cache=PASS"

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 100 * 1024 * 1024 )) \
  || fail "training requires 100 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
log_stage "disk=PASS free_gib=$((AVAILABLE_KIB / 1024 / 1024))"

echo "[geoeffect-primary:preflight] PASS arm=${ARM} steps=${FINAL_STEP} resume=null"
echo "[geoeffect-primary:preflight] contract=${ARM_PREFLIGHT_ROOT}/training_contract.json"
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  exit 0
fi

if [[ "${ARM}" == "imagewam" ]]; then
  TASK_CONFIG="robotwin_flux2_klein_4b_from_init_scaleup15_s15000_imagewam"
  RUN_DIR="${BASELINE_RUN}"
  ARM_OVERRIDES=("${BASELINE_OVERRIDES[@]}")
else
  TASK_CONFIG="robotwin_flux2_klein_4b_geoeffect_from_init_scaleup15_s15000_imagewam"
  RUN_DIR="${METHOD_RUN}"
  ARM_OVERRIDES=("${METHOD_OVERRIDES[@]}")
fi

FINAL_TAG="$(printf 'step_%06d' "${FINAL_STEP}")"
FINAL_WEIGHTS="${RUN_DIR}/checkpoints/weights/${FINAL_TAG}.pt"
if [[ -s "${FINAL_WEIGHTS}" ]]; then
  echo "[geoeffect-primary:done] reuse arm=${ARM} weights=${FINAL_WEIGHTS}"
  exit 0
fi

RESUME_PATH="null"
if [[ -d "${RUN_DIR}/checkpoints/state" ]]; then
  LATEST_STATE="$(find "${RUN_DIR}/checkpoints/state" -mindepth 1 -maxdepth 1 \
    -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  if [[ -n "${LATEST_STATE}" ]]; then
    STATE_STEP="$((10#${LATEST_STATE#step_}))"
    (( STATE_STEP < FINAL_STEP )) || fail "invalid terminal state ${LATEST_STATE}"
    [[ -s "${RUN_DIR}/checkpoints/state/${LATEST_STATE}/trainer_state.json" ]] \
      || fail "incomplete resume state: ${LATEST_STATE}"
    RESUME_PATH="${RUN_DIR}/checkpoints/state/${LATEST_STATE}"
  fi
fi

TRAIN_LOG="${ARM_LOG_ROOT}/train.log"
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
  echo "[geoeffect-primary:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${ARM} ${PROGRESS:-initializing}"
done
STATUS=0
wait "${TRAIN_PID}" || STATUS=$?
if (( STATUS != 0 )); then
  tail -n 240 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${STATUS}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_WEIGHTS}" ]] || fail "missing final weights: ${FINAL_WEIGHTS}"
[[ -s "${RUN_DIR}/checkpoints/state/${FINAL_TAG}/trainer_state.json" ]] \
  || fail "missing final resumable state"

"${PYTHON_BIN}" - "${RUN_DIR}" "${ARM}" "${FINAL_STEP}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
run_dir = Path(sys.argv[1]).resolve()
arm = sys.argv[2]
step = int(sys.argv[3])
tag = f"step_{step:06d}"
state = json.loads((run_dir / "checkpoints/state" / tag / "trainer_state.json").read_text())
assert int(state["global_step"]) == step
payload = {
    "format": "robotwin_geoeffect_primary_completion_v1",
    "status": "PASS",
    "completed_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "arm": arm,
    "global_step": step,
    "weights": str(run_dir / "checkpoints/weights" / f"{tag}.pt"),
    "released_imagewam_policy_loaded": False,
    "mask_prediction": False,
    "geoeffect_enabled": arm == "geoeffect",
}
path = run_dir / "completion.json"
temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
echo "[geoeffect-primary:done] arm=${ARM} weights=${FINAL_WEIGHTS}"
