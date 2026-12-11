#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
NUM_EPOCHS=10
EXPECTED_STEPS=34720
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
LOSS_WEIGHT="${LOSS_WEIGHT:-0.02}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
RUN_ID="${RUN_ID:-libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
RELEASE_CONFIG="${RELEASE_CONFIG:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/config.yaml}"
RELEASE_MODEL="${RELEASE_MODEL:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt}"
TASK_CONFIG="libero_flux2_klein_4b_geoeffect_direct_paper_matched_imagewam"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
FINAL_TAG=step_034720
FINAL_CHECKPOINT="${RUN_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"
MIN_FREE_GIB="${MIN_FREE_GIB:-500}"

fail() { echo "[libero-direct-paper:error] $*" >&2; exit 2; }
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${LOSS_WEIGHT}" == 0.02 ]] || fail "formal control fixes LOSS_WEIGHT=0.02"
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" "${ACTION_INIT}" \
  "${RELEASE_CONFIG}" "${RELEASE_MODEL}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"
fi
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/audit"
available_kib="$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

exec > >(tee -a "${RUN_ROOT}/launcher.log") 2>&1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav WANDB_DISABLED=true

RESOLVED_CONFIG="${RUN_ROOT}/audit/resolved_config.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" \
  "model.flux2_src_path=${FLUX2_SRC}" \
  "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}" \
  "model.action_dit_pretrained_path=${ACTION_INIT}" \
  "model.geometric_effect.loss_weight=${LOSS_WEIGHT}" \
  "data.train.dataset_dirs=${DATASET_DIRS}" \
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
  "output_dir=${RUN_ROOT}" "resume=null" >"${RESOLVED_CONFIG}"

"${PYTHON_BIN}" - "${RELEASE_CONFIG}" "${RESOLVED_CONFIG}" "${ACTION_INIT}" <<'PY'
import sys
from pathlib import Path
import yaml

released = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
method = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
action_init = Path(sys.argv[3]).name

def select(value, dotted):
    for key in dotted.split("."):
        value = value[key]
    return value

shared = (
    "batch_size", "num_workers", "prefetch_factor", "persistent_workers",
    "lr_scheduler_type", "learning_rate", "warmup_steps", "num_epochs",
    "max_steps", "gradient_accumulation_steps", "mixed_precision", "seed",
    "max_grad_norm", "weight_decay", "data.train.num_frames",
    "data.train.global_sample_stride", "data.train.action_video_freq_ratio",
    "data.train.video_size", "data.train.val_set_proportion",
    "data.train.endpoint_frames_only", "data.train.qwen_context_len",
    "data.train.context_len", "data.train.processor.shape_meta",
    "model.action_dit_config", "model.video_scheduler", "model.action_scheduler",
    "model.loss.lambda_video", "model.loss.lambda_action",
)
for dotted in shared:
    assert select(released, dotted) == select(method, dotted), dotted

def normalize_targets(value):
    if isinstance(value, dict):
        out = {key: normalize_targets(item) for key, item in value.items()}
        if isinstance(out.get("_target_"), str):
            out["_target_"] = out["_target_"].replace("fastwam.", "imagewam.")
        return out
    if isinstance(value, list):
        return [normalize_targets(item) for item in value]
    return value

assert normalize_targets(released["data"]["train"]["processor"]["train_transforms"]) == \
       normalize_targets(method["data"]["train"]["processor"]["train_transforms"])
released_aug = normalize_targets(released["data"]["train"]["video_augmentation"])
method_aug = normalize_targets(method["data"]["train"]["video_augmentation"])
assert released_aug == method_aug
assert method["resume"] is None
assert method["batch_size"] == 10 and method["gradient_accumulation_steps"] == 1
assert method["num_epochs"] == 10 and method["max_steps"] is None
assert Path(method["model"]["action_dit_pretrained_path"]).name == action_init
effect = method["model"]["geometric_effect"]
assert effect["enabled"] is True and effect["supervision_mode"] == "direct_alignment"
assert effect["effect_dim"] == 12 and "teacher" not in effect
assert effect["alignment"]["edit_weight"] == 0.0
assert effect["alignment"]["action_weight"] == 0.0
assert effect["alignment"]["agreement_weight"] == 0.5
processor = method["data"]["train"]["processor"]
assert processor.get("mask_sidecar_dir") is None
assert processor.get("geometry_sidecar_dir") is None
print("[libero-direct-paper] published-recipe teacher-free contract: PASS")
PY

echo "[libero-direct-paper] run_id=${RUN_ID} epochs=${NUM_EPOCHS} expected_steps=${EXPECTED_STEPS} global_batch=80"
echo "[libero-direct-paper] init=raw-flux2+libero-action-dit teacher=false"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-direct-paper] preflight passed; training skipped"
  exit 0
fi
if [[ -s "${FINAL_CHECKPOINT}" ]]; then
  echo "[libero-direct-paper] reuse checkpoint=${FINAL_CHECKPOINT}"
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
      "model.geometric_effect.loss_weight=${LOSS_WEIGHT}" \
      "data.train.dataset_dirs=${DATASET_DIRS}" \
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
      "batch_size=10" "gradient_accumulation_steps=1" \
      "num_epochs=${NUM_EPOCHS}" "max_steps=null" \
      "learning_rate=1.0e-4" "warmup_steps=null" \
      "save_every=1000" "eval_every=100" "eval_num_samples=8" \
      "keep_latest_state_only=true" "save_training_state=true" \
      "seed=${SEED}" "resume=null" "output_dir=${RUN_ROOT}" \
      "wandb.enabled=false" "tensorboard.enabled=false"
) >"${TRAIN_LOG}" 2>&1 &
train_pid=$!
while kill -0 "${train_pid}" 2>/dev/null; do
  sleep 60
  progress="$(grep -oE "step=[0-9]+/${EXPECTED_STEPS}" "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[libero-direct-paper:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
done
status=0
wait "${train_pid}" || status=$?
if (( status != 0 )); then
  tail -n 220 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${status}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_CHECKPOINT}" ]] || fail "missing final checkpoint=${FINAL_CHECKPOINT}"
[[ -s "${RUN_ROOT}/checkpoints/state/${FINAL_TAG}/trainer_state.json" ]] \
  || fail "missing final resumable state"
cat >"${RUN_ROOT}/run_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
supervision_mode=direct_alignment
teacher=false
num_epochs=${NUM_EPOCHS}
global_batch=80
optimizer_steps=${EXPECTED_STEPS}
checkpoint=${FINAL_CHECKPOINT}
EOF
echo "[libero-direct-paper] complete checkpoint=${FINAL_CHECKPOINT}"
