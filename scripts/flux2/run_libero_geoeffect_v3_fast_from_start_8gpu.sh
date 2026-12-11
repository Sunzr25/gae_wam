#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
NUM_EPOCHS=10
EXPECTED_STEPS=34720
LOSS_WEIGHT=0.02
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
TASK_CONFIG="libero_flux2_klein_4b_geoeffect_v3_fast_from_start_imagewam"

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
RUN_ID="${RUN_ID:-libero-geoeffect-v3-fast-from-start-e10-lw0p02-seed42-r1}"
RUN_ROOT="${RUNS_ROOT}/${RUN_ID}"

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

FINAL_TAG="step_034720"
FINAL_STATE="${RUN_ROOT}/checkpoints/state/${FINAL_TAG}"
FINAL_WEIGHTS="${RUN_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"
MIN_FREE_GIB="${MIN_FREE_GIB:-350}"

fail() { echo "[libero-fast-v3-from-start:error] $*" >&2; exit 2; }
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

mkdir -p "${RUN_ROOT}/audit" "${RUN_ROOT}/logs"
available_kib="$(df -Pk "${RUNS_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read output-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

exec > >(tee -a "${RUN_ROOT}/launcher.log") 2>&1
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
  "model.geometric_effect.training.geo_schedule=from_start"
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
  "save_every=2000"
  "eval_every=100"
  "eval_num_samples=8"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "seed=${SEED}"
  "resume=null"
  "output_dir=${RUN_ROOT}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

RESOLVED_CONFIG="${RUN_ROOT}/audit/resolved_config.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" >"${RESOLVED_CONFIG}"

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
assert cfg["resume"] is None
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
assert training["geo_schedule"] == "from_start"
assert training["save_shared_prefix_checkpoint"] is False
assert int(effect["loss_start_step"]) == 0
assert int(effect["loss_ramp_steps"]) == 100
print("[libero-fast-v3-from-start] resolved contract: PASS")
PY

echo "[libero-fast-v3-from-start] run=${RUN_ROOT}"
echo "[libero-fast-v3-from-start] init=raw-flux2+libero-action-dit resume=null"
echo "[libero-fast-v3-from-start] teacher=fast_v3 schedule=from_start legacy_ramp=100"
echo "[libero-fast-v3-from-start] epochs=${NUM_EPOCHS} expected_steps=${EXPECTED_STEPS} global_batch=80"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-fast-v3-from-start] preflight passed; no training started"
  exit 0
fi
if [[ -s "${FINAL_WEIGHTS}" && -s "${FINAL_STATE}/trainer_state.json" ]]; then
  echo "[libero-fast-v3-from-start] reuse completed checkpoint=${FINAL_WEIGHTS}"
  exit 0
fi

TRAIN_LOG="${RUN_ROOT}/logs/train.log"
(
  TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "${COMMON_OVERRIDES[@]}"
) >"${TRAIN_LOG}" 2>&1 &
train_pid=$!
while kill -0 "${train_pid}" 2>/dev/null; do
  sleep 60
  progress="$(grep -oE "step=[0-9]+/${EXPECTED_STEPS}" "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[libero-fast-v3-from-start:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
done
status=0
wait "${train_pid}" || status=$?
if (( status != 0 )); then
  tail -n 240 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${status}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_WEIGHTS}" ]] || fail "training returned without ${FINAL_WEIGHTS}"
[[ -s "${FINAL_STATE}/trainer_state.json" ]] || fail "missing final resumable state"

cat >"${RUN_ROOT}/run_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
experiment=geoeffect_v3_fast_from_start
initialization=raw_flux2_plus_libero_action_dit
resume=null
total_steps=${EXPECTED_STEPS}
loss_weight=${LOSS_WEIGHT}
teacher_3d=fast_v3
geo_schedule=from_start
gradient_routing=full
checkpoint=${FINAL_WEIGHTS}
EOF
echo "[libero-fast-v3-from-start] complete checkpoint=${FINAL_WEIGHTS}"
