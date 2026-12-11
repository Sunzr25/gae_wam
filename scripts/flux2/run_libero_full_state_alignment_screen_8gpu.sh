#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
STEPS="${STEPS:-2500}"
SEED="${SEED:-42}"
ZERO_STAGE="${ZERO_STAGE:-1}"
LOSS_WEIGHT="${LOSS_WEIGHT:-0.02}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/full_state_alignment/libero}"
RUN_ID="${RUN_ID:-libero-full-state-align-s${STEPS}-lw${LOSS_WEIGHT//./p}-seed${SEED}-r1}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
DATASET_STATS="${DATASET_STATS:-/data/user/gae_wam/ImageWAM/runs/libero-imagewam-paper-repro-e10-seed42-r1/dataset_stats.json}"
MIN_FREE_GIB="${MIN_FREE_GIB:-80}"
TASK_CONFIG=libero_flux2_klein_4b_full_state_alignment_screen_imagewam
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"
FINAL_CHECKPOINT="${RUN_ROOT}/checkpoints/weights/${STEP_TAG}.pt"

fail() {
  echo "[full-state-align:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${STEPS}" =~ ^[1-9][0-9]*$ ]] || fail "STEPS must be a positive integer"
[[ "${LOSS_WEIGHT}" =~ ^[0-9]+([.][0-9]+)?$ ]] || fail "LOSS_WEIGHT must be non-negative"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" "${ACTION_INIT}" \
  "${DATASET_STATS}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/audit"
available_kib="$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read output-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"


if [[ -z "${GPU_QUEUE_TASK_ID:-}" ]]; then
  exec > >(tee -a "${RUN_ROOT}/launcher.log") 2>&1
fi
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export WANDB_DISABLED=true

RESOLVED_CONFIG="${RUN_ROOT}/audit/resolved_config.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" \
  "model.flux2_src_path=${FLUX2_SRC}" \
  "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}" \
  "model.action_dit_pretrained_path=${ACTION_INIT}" \
  "model.full_state_alignment.loss_weight=${LOSS_WEIGHT}" \
  "data.train.dataset_dirs=${DATASET_DIRS}" \
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
  "data.train.pretrained_norm_stats=${DATASET_STATS}" \
  "max_steps=${STEPS}" "save_every=${STEPS}" \
  "seed=${SEED}" \
  "output_dir=${RUN_ROOT}" "resume=null" \
  >"${RESOLVED_CONFIG}"

"${PYTHON_BIN}" - "${RESOLVED_CONFIG}" "${STEPS}" "${LOSS_WEIGHT}" <<'PY'
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
steps = int(sys.argv[2])
loss_weight = float(sys.argv[3])
module = cfg["model"]["full_state_alignment"]
processor = cfg["data"]["train"]["processor"]
assert cfg["resume"] is None
assert cfg["max_steps"] == steps
assert cfg["batch_size"] == 10
assert cfg["gradient_accumulation_steps"] == 1
assert cfg["seed"] == 42 or isinstance(cfg["seed"], int)
assert cfg["model"].get("mask_enabled", False) is False
assert not cfg["model"].get("geometric_effect", {}).get("enabled", False)
assert module["enabled"] is True
assert module["architecture_version"] == "full_vae_latent_transition_v1"
assert module["target_space"] == "flux2_vae_latent"
assert module["state_grid"] == [8, 16]
assert float(module["loss_weight"]) == loss_weight
assert processor.get("mask_sidecar_dir") is None
assert processor.get("geometry_sidecar_dir") is None
print("[full-state-align] resolved from-init, mask-free contract: PASS")
PY

echo "[full-state-align] run_id=${RUN_ID}"
echo "[full-state-align] init=raw-flux2+libero-action-dit resume=null"
echo "[full-state-align] target=8x16x128 fixed FLUX-VAE endpoint latent"
echo "[full-state-align] steps=${STEPS} global_batch=80 loss_weight=${LOSS_WEIGHT}"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[full-state-align] preflight passed; training skipped"
  exit 0
fi
if [[ -s "${FINAL_CHECKPOINT}" ]]; then
  echo "[full-state-align] reuse completed checkpoint=${FINAL_CHECKPOINT}"
  exit 0
fi

TRAIN_LOG="${RUN_ROOT}/logs/train.log"
(
  TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "model.flux2_src_path=${FLUX2_SRC}" \
      "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
      "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
      "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}" \
      "model.action_dit_pretrained_path=${ACTION_INIT}" \
      "model.full_state_alignment.loss_weight=${LOSS_WEIGHT}" \
      "data.train.dataset_dirs=${DATASET_DIRS}" \
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
      "data.train.pretrained_norm_stats=${DATASET_STATS}" \
      "batch_size=10" "gradient_accumulation_steps=1" \
      "max_steps=${STEPS}" "save_every=${STEPS}" "eval_every=0" \
      "keep_latest_state_only=true" "save_training_state=true" \
      "seed=${SEED}" "resume=null" "output_dir=${RUN_ROOT}" \
      "wandb.enabled=false" "tensorboard.enabled=false"
) >"${TRAIN_LOG}" 2>&1 &
train_pid=$!
while kill -0 "${train_pid}" 2>/dev/null; do
  sleep 60
  progress="$(grep -oE "step=[0-9]+/${STEPS}" "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[full-state-align:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
done
status=0
wait "${train_pid}" || status=$?
if (( status != 0 )); then
  tail -n 200 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${status}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_CHECKPOINT}" ]] || fail "training returned without ${FINAL_CHECKPOINT}"
echo "[full-state-align] complete checkpoint=${FINAL_CHECKPOINT}"
