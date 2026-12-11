#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
NUM_EPOCHS=10
TOTAL_STEPS=34720
SHARED_PREFIX_STEP=6944
LOSS_WEIGHT=0.02
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
TASK_CONFIG="libero_flux2_klein_4b_geoeffect_v3_fast_staged_imagewam"

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
PREFIX_RUN_ID="${PREFIX_RUN_ID:-libero-geoeffect-v3-shared-prefix-e10-seed42-r1}"
METHOD_RUN_ID="${METHOD_RUN_ID:-libero-geoeffect-v3-fast-staged-e10-lw0p02-seed42-r1}"
PREFIX_ROOT="${RUNS_ROOT}/${PREFIX_RUN_ID}"
METHOD_ROOT="${RUNS_ROOT}/${METHOD_RUN_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
NORM_STATS="${NORM_STATS:-${RUNS_ROOT}/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/dataset_stats.json}"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"

PREFIX_TAG="geoeffect_v3_shared_prefix_step006944"
PREFIX_STATE="${PREFIX_ROOT}/checkpoints/state/${PREFIX_TAG}"
PREFIX_WEIGHTS="${PREFIX_ROOT}/checkpoints/weights/${PREFIX_TAG}.pt"
FINAL_TAG="step_034720"
FINAL_STATE="${METHOD_ROOT}/checkpoints/state/${FINAL_TAG}"
FINAL_WEIGHTS="${METHOD_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"
MIN_FREE_GIB="${MIN_FREE_GIB:-350}"

fail() { echo "[libero-fast-v3-staged:error] $*" >&2; exit 2; }
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" "${ACTION_INIT}" \
  "${NORM_STATS}" "${MASK_SIDECAR_DIR}/manifest.json" \
  "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p "${PREFIX_ROOT}/audit" "${PREFIX_ROOT}/logs" \
  "${METHOD_ROOT}/audit" "${METHOD_ROOT}/logs"
available_kib="$(df -Pk "${RUNS_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read output-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

exec > >(tee -a "${METHOD_ROOT}/launcher.log") 2>&1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export WANDB_DISABLED=true

COMMON_OVERRIDES=(
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}"
  "model.action_dit_pretrained_path=${ACTION_INIT}"
  "model.geometric_effect.loss_weight=${LOSS_WEIGHT}"
  "model.geometric_effect.teacher_3d.version=fast_v3"
  "model.geometric_effect.training.geo_schedule=shared_prefix_staged"
  "data.train.dataset_dirs=${DATASET_DIRS}"
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
  "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
  "data.train.pretrained_norm_stats=${NORM_STATS}"
  "batch_size=10"
  "gradient_accumulation_steps=1"
  "num_epochs=${NUM_EPOCHS}"
  "max_steps=null"
  "learning_rate=1.0e-4"
  "warmup_steps=null"
  "eval_every=100"
  "eval_num_samples=8"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "seed=${SEED}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

RESOLVED_CONFIG="${METHOD_ROOT}/audit/resolved_config.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" \
  "stop_after_shared_prefix=false" "save_every=2000" \
  "resume=${PREFIX_STATE}" "output_dir=${METHOD_ROOT}" \
  >"${RESOLVED_CONFIG}"

"${PYTHON_BIN}" - "${RESOLVED_CONFIG}" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
effect = cfg["model"]["geometric_effect"]
teacher = effect["teacher_3d"]
training = effect["training"]
assert cfg["batch_size"] == 10
assert cfg["gradient_accumulation_steps"] == 1
assert cfg["num_epochs"] == 10 and cfg["max_steps"] is None
assert cfg["learning_rate"] == 1.0e-4 and cfg["seed"] == 42
assert cfg["model"].get("mask_enabled", False) is False
assert cfg["data"]["train"]["context_len"] == 128
assert cfg["data"]["train"]["processor"]["mask_temporal_radius"] == 2
assert cfg["data"]["train"]["video_augmentation"]["geometry_consistent_spatial"] is True
assert float(effect["loss_weight"]) == 0.02
assert effect["geo_loss"]["mode"] == "full_grounded_alignment"
assert teacher["version"] == "fast_v3"
assert teacher["informativeness"]["enabled"] is True
assert teacher["informativeness"]["motion_scale"] is None
assert effect["alignment"]["mode"] == "none"
assert effect["gradient_routing"]["mode"] == "full"
assert training["geo_schedule"] == "shared_prefix_staged"
assert float(training["stage1_ratio"]) == 0.20
assert float(training["geo_ramp_ratio"]) == 0.20
assert training["save_shared_prefix_checkpoint"] is True
print("[libero-fast-v3-staged] resolved contract: PASS")
PY

echo "[libero-fast-v3-staged] prefix=${PREFIX_ROOT}"
echo "[libero-fast-v3-staged] run=${METHOD_ROOT}"
echo "[libero-fast-v3-staged] schedule=stage1:0-${SHARED_PREFIX_STEP},ramp:${SHARED_PREFIX_STEP}-$((2 * SHARED_PREFIX_STEP)),full:$((2 * SHARED_PREFIX_STEP))-${TOTAL_STEPS}"
echo "[libero-fast-v3-staged] teacher=fast_v3 loss_weight=${LOSS_WEIGHT} routing=full"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-fast-v3-staged] preflight passed; no training started"
  exit 0
fi

run_training() {
  local phase="$1" output_root="$2" resume_path="$3" stop_at_prefix="$4" save_every="$5"
  local train_log="${output_root}/logs/train.log"
  echo "[libero-fast-v3-staged] starting phase=${phase} resume=${resume_path}"
  (
    TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}" \
        "stop_after_shared_prefix=${stop_at_prefix}" \
        "save_every=${save_every}" \
        "resume=${resume_path}" \
        "output_dir=${output_root}"
  ) >"${train_log}" 2>&1 &
  local train_pid=$!
  while kill -0 "${train_pid}" 2>/dev/null; do
    sleep 60
    local progress
    progress="$(grep -oE 'step=[0-9]+/[0-9]+' "${train_log}" | tail -n 1 || true)"
    echo "[libero-fast-v3-staged:heartbeat] phase=${phase} $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
  done
  local status=0
  wait "${train_pid}" || status=$?
  if (( status != 0 )); then
    tail -n 240 "${train_log}" >&2 || true
    fail "phase=${phase} exited status=${status}; inspect ${train_log}"
  fi
}

if [[ ! -s "${PREFIX_STATE}/trainer_state.json" ]]; then
  run_training shared_prefix "${PREFIX_ROOT}" null true 0
fi
[[ -s "${PREFIX_WEIGHTS}" ]] || fail "missing shared-prefix weights: ${PREFIX_WEIGHTS}"
[[ -s "${PREFIX_STATE}/trainer_state.json" ]] || fail "missing shared-prefix state: ${PREFIX_STATE}"
"${PYTHON_BIN}" - "${PREFIX_STATE}/trainer_state.json" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1], encoding="utf-8"))
assert state["checkpoint_kind"] == "geoeffect_v3_shared_prefix"
assert state["global_step"] == 6944
assert state["scheduler_horizon"] == 34720
assert state["scheduler_last_epoch"] == 6944
assert state["world_size"] == 8
assert state["batch_size_per_rank"] == 10
assert state["gradient_accumulation_steps"] == 1
assert state["seed"] == 42
print("[libero-fast-v3-staged] shared-prefix full-state contract: PASS")
PY

if [[ ! -s "${FINAL_WEIGHTS}" ]]; then
  run_training fast_v3_staged "${METHOD_ROOT}" "${PREFIX_STATE}" false 2000
fi
[[ -s "${FINAL_WEIGHTS}" ]] || fail "missing final weights: ${FINAL_WEIGHTS}"
[[ -s "${FINAL_STATE}/trainer_state.json" ]] || fail "missing final resumable state: ${FINAL_STATE}"
cat >"${METHOD_ROOT}/run_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
experiment=geoeffect_v3_fast_staged
shared_prefix_state=${PREFIX_STATE}
shared_prefix_step=${SHARED_PREFIX_STEP}
total_steps=${TOTAL_STEPS}
loss_weight=${LOSS_WEIGHT}
teacher_3d=fast_v3
geo_schedule=shared_prefix_staged
gradient_routing=full
checkpoint=${FINAL_WEIGHTS}
EOF
echo "[libero-fast-v3-staged] complete checkpoint=${FINAL_WEIGHTS}"
