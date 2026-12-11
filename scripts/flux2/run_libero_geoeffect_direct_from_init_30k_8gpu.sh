#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
STEPS=30000
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
LOSS_WEIGHT="${LOSS_WEIGHT:-0.02}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_direct_alignment_from_init_30k}"
DIRECT_ID="${DIRECT_ID:-libero-direct-align-no-teacher-s30000-seed42-$(date -u +%Y%m%d_%H%M%S)}"
DIRECT_ROOT="${OUTPUT_ROOT}/${DIRECT_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"

fail() {
  echo "[libero-direct-align:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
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

mkdir -p "${DIRECT_ROOT}/logs" "${DIRECT_ROOT}/audit"
available_kib="$(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read output-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

exec > >(tee -a "${DIRECT_ROOT}/launcher.log") 2>&1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav

DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
TASK_CONFIG="libero_flux2_klein_4b_geoeffect_direct_from_init_imagewam"
FINAL_CHECKPOINT="${DIRECT_ROOT}/checkpoints/weights/step_030000.pt"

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
  "data.train.pretrained_norm_stats=${DATASET_STATS}" \
  "output_dir=${DIRECT_ROOT}" "resume=null" \
  >"${DIRECT_ROOT}/audit/resolved_config.yaml"

"${PYTHON_BIN}" - "${DIRECT_ROOT}/audit/resolved_config.yaml" <<'PY'
import sys
import yaml

cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
effect = cfg["model"]["geometric_effect"]
processor = cfg["data"]["train"]["processor"]
assert cfg["resume"] is None
assert cfg["max_steps"] == 30000
assert cfg["batch_size"] == 6
assert cfg["gradient_accumulation_steps"] == 1
assert cfg["model"].get("mask_enabled", False) is False
assert effect["enabled"] is True
assert effect["supervision_mode"] == "direct_alignment"
assert effect["effect_dim"] == 12
assert "teacher" not in effect
assert processor.get("mask_sidecar_dir") is None
assert processor.get("geometry_sidecar_dir") is None
assert processor.get("mask_required") is None
assert processor.get("geometry_required") is None
print("[libero-direct-align] resolved teacher-free from-init contract: PASS")
PY

echo "[libero-direct-align] id=${DIRECT_ID}"
echo "[libero-direct-align] init=raw-flux2+action-dit resume=null"
echo "[libero-direct-align] teacher=false effect_dim=12 loss_weight=${LOSS_WEIGHT}"
echo "[libero-direct-align] steps=${STEPS} seed=${SEED} global_batch=48"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-direct-align] preflight passed; training skipped"
  exit 0
fi
if [[ -s "${FINAL_CHECKPOINT}" ]]; then
  echo "[libero-direct-align] reuse completed checkpoint=${FINAL_CHECKPOINT}"
  exit 0
fi

TRAIN_LOG="${DIRECT_ROOT}/logs/train.log"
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
      "data.train.pretrained_norm_stats=${DATASET_STATS}" \
      "batch_size=6" "gradient_accumulation_steps=1" \
      "max_steps=${STEPS}" "save_every=2000" "eval_every=0" \
      "keep_latest_state_only=true" "save_training_state=true" \
      "seed=${SEED}" "resume=null" "output_dir=${DIRECT_ROOT}" \
      "wandb.enabled=false" "tensorboard.enabled=false"
) >"${TRAIN_LOG}" 2>&1 &
train_pid=$!
while kill -0 "${train_pid}" 2>/dev/null; do
  sleep 60
  progress="$(grep -oE 'step=[0-9]+/30000' "${TRAIN_LOG}" | tail -n 1 || true)"
  echo "[libero-direct-align:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
done
status=0
wait "${train_pid}" || status=$?
if (( status != 0 )); then
  tail -n 200 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${status}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_CHECKPOINT}" ]] || fail "training returned without ${FINAL_CHECKPOINT}"
cat >"${DIRECT_ROOT}/run_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
supervision_mode=direct_alignment
teacher=false
checkpoint=${FINAL_CHECKPOINT}
EOF
echo "[libero-direct-align] training complete checkpoint=${FINAL_CHECKPOINT}"

