#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
NUM_EPOCHS=10
TOTAL_STEPS=34720
SHARED_PREFIX_STEP=3472
LOSS_WEIGHT=0.02
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"


BRANCHES="${BRANCHES:-method,control}"

METHOD_TASK="libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_imagewam"
CONTROL_TASK="libero_flux2_klein_4b_geoeffect_v3_1_gradient_coupling_control_imagewam"

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"

PREFIX_RUN_ID="${PREFIX_RUN_ID:-libero-geoeffect-v3-1-heads-prefix-e10-seed42-r1}"
METHOD_RUN_ID="${METHOD_RUN_ID:-libero-geoeffect-v3-1-gradient-coupling-e10-lw0p02-seed42-r1}"
CONTROL_RUN_ID="${CONTROL_RUN_ID:-libero-geoeffect-v3-1-matched-control-e10-seed42-r1}"
PREFIX_ROOT="${RUNS_ROOT}/${PREFIX_RUN_ID}"
METHOD_ROOT="${RUNS_ROOT}/${METHOD_RUN_ID}"
CONTROL_ROOT="${RUNS_ROOT}/${CONTROL_RUN_ID}"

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

PREFIX_TAG="geoeffect_v3_1_heads_prefix_step003472"
PREFIX_STATE="${PREFIX_ROOT}/checkpoints/state/${PREFIX_TAG}"
PREFIX_WEIGHTS="${PREFIX_ROOT}/checkpoints/weights/${PREFIX_TAG}.pt"
FINAL_TAG="step_034720"
METHOD_FINAL_STATE="${METHOD_ROOT}/checkpoints/state/${FINAL_TAG}"
METHOD_FINAL_WEIGHTS="${METHOD_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"
CONTROL_FINAL_STATE="${CONTROL_ROOT}/checkpoints/state/${FINAL_TAG}"
CONTROL_FINAL_WEIGHTS="${CONTROL_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"
MIN_FREE_GIB="${MIN_FREE_GIB:-350}"

fail() { echo "[libero-geoeffect-v31:error] $*" >&2; exit 2; }

case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "PREFLIGHT_ONLY must be true or false" ;;
esac

declare -A REQUESTED=( [method]=false [control]=false )
IFS=',' read -r -a requested_branches <<<"${BRANCHES}"
for branch in "${requested_branches[@]}"; do
  [[ -n "${REQUESTED[${branch}]+x}" ]] \
    || fail "BRANCHES contains unsupported branch: ${branch}"
  REQUESTED["${branch}"]=true
done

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
  [[ "${visible_gpus}" -eq 8 ]] \
    || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p \
  "${PREFIX_ROOT}/audit" "${PREFIX_ROOT}/logs" \
  "${METHOD_ROOT}/audit" "${METHOD_ROOT}/logs" \
  "${CONTROL_ROOT}/audit" "${CONTROL_ROOT}/logs"
available_kib="$(df -Pk "${RUNS_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] \
  || fail "cannot read output-disk capacity"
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
  "model.geometric_effect.teacher_3d.version=v1"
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

resolve_and_check_config() {
  local task="$1"
  local expected_control="$2"
  local output_file="$3"
  "${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
    "task=${task}" "${COMMON_OVERRIDES[@]}" \
    "stop_after_shared_prefix=false" "save_every=2000" \
    "resume=${PREFIX_STATE}" "output_dir=/tmp/geoeffect-v31-config-audit" \
    >"${output_file}"
  "${PYTHON_BIN}" - "${output_file}" "${expected_control}" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected_control = sys.argv[2] == "true"
effect = cfg["model"]["geometric_effect"]
training = effect["training"]
assert cfg["batch_size"] == 10
assert cfg["gradient_accumulation_steps"] == 1
assert cfg["num_epochs"] == 10 and cfg["max_steps"] is None
assert cfg["seed"] == 42
assert cfg["model"].get("mask_enabled", False) is False
assert float(effect["loss_weight"]) == 0.02
assert effect["geo_loss"]["mode"] == "full_grounded_alignment"
assert effect["teacher_3d"]["version"] == "v1"
assert effect["alignment"]["mode"] == "none"
assert effect["gradient_routing"]["mode"] == "full"
assert training["geo_schedule"] == "gradient_coupling_staged"
assert float(training["stage1_ratio"]) == 0.10
assert float(training["coupling_ramp_ratio"]) == 0.10
assert training["save_shared_prefix_checkpoint"] is True
assert bool(training["control_after_shared_prefix"]) is expected_control
assert effect["view_effect"]["orientation"] is False
assert effect["image_loss"]["handoff"] is False
print("[libero-geoeffect-v31] resolved config contract: PASS")
PY
}

resolve_and_check_config \
  "${METHOD_TASK}" false "${METHOD_ROOT}/audit/resolved_method.yaml"
resolve_and_check_config \
  "${CONTROL_TASK}" true "${CONTROL_ROOT}/audit/resolved_control.yaml"

echo "[libero-geoeffect-v31] prefix=${PREFIX_ROOT}"
echo "[libero-geoeffect-v31] method=${METHOD_ROOT}"
echo "[libero-geoeffect-v31] control=${CONTROL_ROOT}"
echo "[libero-geoeffect-v31] branches=${BRANCHES}"
echo "[libero-geoeffect-v31] schedule=heads-only:0-${SHARED_PREFIX_STEP},coupling-ramp:${SHARED_PREFIX_STEP}-$((2 * SHARED_PREFIX_STEP)),full:$((2 * SHARED_PREFIX_STEP))-${TOTAL_STEPS}"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-geoeffect-v31] preflight passed; no training started"
  exit 0
fi

latest_resumable_state() {
  local output_root="$1"
  local fallback="$2"
  local latest=""
  if [[ -d "${output_root}/checkpoints/state" ]]; then
    latest="$(
      find "${output_root}/checkpoints/state" -mindepth 1 -maxdepth 1 \
        -type d -name 'step_*' -print | sort -V | tail -n 1
    )"
  fi
  if [[ -n "${latest}" && -s "${latest}/trainer_state.json" ]]; then
    echo "${latest}"
  else
    echo "${fallback}"
  fi
}

run_training() {
  local phase="$1"
  local task="$2"
  local output_root="$3"
  local resume_path="$4"
  local stop_at_prefix="$5"
  local save_every="$6"
  local train_log="${output_root}/logs/train.log"

  echo "[libero-geoeffect-v31] starting phase=${phase} resume=${resume_path}"
  (
    TASK="${task}" ZERO_STAGE="${ZERO_STAGE}" \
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
    echo "[libero-geoeffect-v31:heartbeat] phase=${phase} $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
  done
  local status=0
  wait "${train_pid}" || status=$?
  if (( status != 0 )); then
    tail -n 240 "${train_log}" >&2 || true
    fail "phase=${phase} exited status=${status}; inspect ${train_log}"
  fi
}

if [[ ! -s "${PREFIX_STATE}/trainer_state.json" ]]; then
  run_training shared_prefix "${METHOD_TASK}" "${PREFIX_ROOT}" null true 0
fi
[[ -s "${PREFIX_WEIGHTS}" ]] \
  || fail "missing shared-prefix weights: ${PREFIX_WEIGHTS}"
[[ -s "${PREFIX_STATE}/trainer_state.json" ]] \
  || fail "missing shared-prefix state: ${PREFIX_STATE}"
"${PYTHON_BIN}" - "${PREFIX_STATE}/trainer_state.json" <<'PY'
import json
import sys

state = json.load(open(sys.argv[1], encoding="utf-8"))
assert state["checkpoint_kind"] == "geoeffect_v3_1_heads_prefix"
assert state["global_step"] == 3472
assert state["scheduler_horizon"] == 34720
assert state["world_size"] == 8
assert state["batch_size_per_rank"] == 10
assert state["gradient_accumulation_steps"] == 1
exposure = state["geoeffect_exposure"]
assert exposure["nominal"] > 0.0
assert exposure["lr_weighted_head"] > 0.0
assert exposure["lr_weighted_backbone"] == 0.0
print("[libero-geoeffect-v31] shared-prefix full-state contract: PASS")
PY

cat >"${PREFIX_ROOT}/run_status.txt" <<EOF
status=shared_prefix_ready
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
global_step=${SHARED_PREFIX_STEP}
scheduler_horizon=${TOTAL_STEPS}
state=${PREFIX_STATE}
weights=${PREFIX_WEIGHTS}
EOF

if [[ "${REQUESTED[method]}" == true && ! -s "${METHOD_FINAL_WEIGHTS}" ]]; then
  method_resume="$(latest_resumable_state "${METHOD_ROOT}" "${PREFIX_STATE}")"
  run_training method "${METHOD_TASK}" "${METHOD_ROOT}" "${method_resume}" false 2000
fi
if [[ "${REQUESTED[method]}" == true ]]; then
  [[ -s "${METHOD_FINAL_WEIGHTS}" ]] \
    || fail "missing method final weights: ${METHOD_FINAL_WEIGHTS}"
  [[ -s "${METHOD_FINAL_STATE}/trainer_state.json" ]] \
    || fail "missing method final state: ${METHOD_FINAL_STATE}"
fi

if [[ "${REQUESTED[control]}" == true && ! -s "${CONTROL_FINAL_WEIGHTS}" ]]; then
  control_resume="$(latest_resumable_state "${CONTROL_ROOT}" "${PREFIX_STATE}")"
  run_training control "${CONTROL_TASK}" "${CONTROL_ROOT}" "${control_resume}" false 2000
fi
if [[ "${REQUESTED[control]}" == true ]]; then
  [[ -s "${CONTROL_FINAL_WEIGHTS}" ]] \
    || fail "missing control final weights: ${CONTROL_FINAL_WEIGHTS}"
  [[ -s "${CONTROL_FINAL_STATE}/trainer_state.json" ]] \
    || fail "missing control final state: ${CONTROL_FINAL_STATE}"
fi

cat >"${METHOD_ROOT}/v31_group_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
branches=${BRANCHES}
shared_prefix_state=${PREFIX_STATE}
shared_prefix_step=${SHARED_PREFIX_STEP}
total_steps=${TOTAL_STEPS}
method_checkpoint=${METHOD_FINAL_WEIGHTS}
control_checkpoint=${CONTROL_FINAL_WEIGHTS}
EOF
echo "[libero-geoeffect-v31] requested branches complete"
