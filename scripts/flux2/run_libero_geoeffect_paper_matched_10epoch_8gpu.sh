#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
NUM_EPOCHS=10
EXPECTED_STEPS=34720
SEED=42
ZERO_STAGE="${ZERO_STAGE:-1}"
LOSS_WEIGHT="${LOSS_WEIGHT:-0.02}"
METHOD_VARIANT="${METHOD_VARIANT:-2d3d}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_paper_matched}"
case "${LOSS_WEIGHT}" in
  0.01) LOSS_TAG="0p01" ;;
  0.02) LOSS_TAG="0p02" ;;
  0.05) LOSS_TAG="0p05" ;;
  *)
    echo "[libero-geoeffect-paper:error] LOSS_WEIGHT must be one of 0.01, 0.02, or 0.05; got ${LOSS_WEIGHT}" >&2
    exit 2
    ;;
esac
case "${METHOD_VARIANT}" in
  2d3d)
    TASK_CONFIG="libero_flux2_klein_4b_geoeffect_paper_matched_imagewam"
    EXPECT_ENABLE_3D=true
    REQUIRE_GEOMETRY=true
    DEFAULT_RUN_ID="libero-geoeffect-paper-matched-e10-lw${LOSS_TAG}-seed42-r1"
    ;;
  2d)
    TASK_CONFIG="libero_flux2_klein_4b_geoeffect_2d_paper_matched_imagewam"
    EXPECT_ENABLE_3D=false
    REQUIRE_GEOMETRY=false
    DEFAULT_RUN_ID="libero-geoeffect-2d-paper-matched-e10-lw${LOSS_TAG}-seed42-r1"
    ;;
  *)
    echo "[libero-geoeffect-paper:error] METHOD_VARIANT must be 2d3d or 2d; got ${METHOD_VARIANT}" >&2
    exit 2
    ;;
esac
RUN_ID="${RUN_ID:-${DEFAULT_RUN_ID}}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"

RELEASE_ROOT="${RELEASE_ROOT:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b}"
RELEASE_CONFIG="${RELEASE_CONFIG:-${RELEASE_ROOT}/config.yaml}"
RELEASE_MODEL="${RELEASE_MODEL:-${RELEASE_ROOT}/model.pt}"
TEACHER_AUDIT="${TEACHER_AUDIT:-${REPO_ROOT}/artifacts/geoeffect/libero_teacher_audit_4096_seed20260822.json}"
MIN_FREE_GIB="${MIN_FREE_GIB:-500}"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
FINAL_TAG="step_034720"
FINAL_CHECKPOINT="${RUN_ROOT}/checkpoints/weights/${FINAL_TAG}.pt"

fail() {
  echo "[libero-geoeffect-paper:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" "${ACTION_INIT}" \
  "${RELEASE_CONFIG}" "${RELEASE_MODEL}" "${TEACHER_AUDIT}" \
  "${MASK_SIDECAR_DIR}/manifest.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
if [[ "${REQUIRE_GEOMETRY}" == true ]]; then
  [[ -s "${GEOMETRY_SIDECAR_DIR}/manifest.json" ]] \
    || fail "missing geometry manifest: ${GEOMETRY_SIDECAR_DIR}/manifest.json"
fi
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

exec > >(tee -a "${RUN_ROOT}/launcher.log") 2>&1
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export WANDB_DISABLED=true

RESOLVED_CONFIG="${RUN_ROOT}/audit/resolved_config.yaml"
GEOMETRY_OVERRIDES=()
if [[ "${REQUIRE_GEOMETRY}" == true ]]; then
  GEOMETRY_OVERRIDES+=("data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}")
fi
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
  "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}" \
  "${GEOMETRY_OVERRIDES[@]}" \
  "output_dir=${RUN_ROOT}" "resume=null" \
  >"${RESOLVED_CONFIG}"

"${PYTHON_BIN}" - "${RELEASE_CONFIG}" "${RESOLVED_CONFIG}" "${ACTION_INIT}" "${LOSS_WEIGHT}" "${EXPECT_ENABLE_3D}" <<'PY'
import sys
from pathlib import Path

import yaml

released = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
method = yaml.safe_load(Path(sys.argv[2]).read_text(encoding="utf-8"))
action_init = Path(sys.argv[3]).name
loss_weight = float(sys.argv[4])
expect_enable_3d = sys.argv[5].lower() == "true"

def select(value, dotted):
    for key in dotted.split("."):
        value = value[key]
    return value

shared = (
    "batch_size",
    "num_workers",
    "prefetch_factor",
    "persistent_workers",
    "lr_scheduler_type",
    "learning_rate",
    "warmup_steps",
    "num_epochs",
    "max_steps",
    "gradient_accumulation_steps",
    "mixed_precision",
    "seed",
    "max_grad_norm",
    "weight_decay",
    "data.train.num_frames",
    "data.train.global_sample_stride",
    "data.train.action_video_freq_ratio",
    "data.train.video_size",
    "data.train.val_set_proportion",
    "data.train.endpoint_frames_only",
    "data.train.qwen_context_len",
    "data.train.context_len",
    "data.train.processor.shape_meta",
    "model.action_dit_config",
    "model.video_scheduler",
    "model.action_scheduler",
    "model.loss.lambda_video",
    "model.loss.lambda_action",
)
for dotted in shared:
    assert select(released, dotted) == select(method, dotted), dotted

def normalize_target_names(value):
    if isinstance(value, dict):
        normalized = {key: normalize_target_names(item) for key, item in value.items()}
        target = normalized.get("_target_")
        if isinstance(target, str):
            normalized["_target_"] = target.replace("fastwam.", "imagewam.")
        return normalized
    if isinstance(value, list):
        return [normalize_target_names(item) for item in value]
    return value

assert normalize_target_names(released["data"]["train"]["processor"]["train_transforms"]) == \
    normalize_target_names(method["data"]["train"]["processor"]["train_transforms"])

released_aug = dict(released["data"]["train"]["video_augmentation"])
method_aug = dict(method["data"]["train"]["video_augmentation"])
method_aug.pop("geometry_consistent_spatial")
released_aug.pop("_target_", None)
method_aug.pop("_target_", None)
assert released_aug == method_aug
assert [Path(value).name for value in method["data"]["train"]["dataset_dirs"]] == [
    Path(value).name for value in released["data"]["train"]["dataset_dirs"]
]
assert method["resume"] is None
assert method["batch_size"] == 10
assert method["gradient_accumulation_steps"] == 1
assert method["num_epochs"] == 10
assert method["max_steps"] is None
assert method["learning_rate"] == 1.0e-4
assert Path(method["model"]["action_dit_pretrained_path"]).name == action_init
assert method["model"].get("mask_enabled", False) is False
assert "lambda_mask" not in method["model"]["loss"]
effect = method["model"]["geometric_effect"]
assert effect["enabled"] is True
assert bool(effect["teacher"]["enable_3d"]) is expect_enable_3d
assert float(effect["loss_weight"]) == loss_weight
print("[libero-geoeffect-paper] published-recipe from-init contract: PASS")
PY

echo "[libero-geoeffect-paper] run_id=${RUN_ID}"
echo "[libero-geoeffect-paper] method_variant=${METHOD_VARIANT} enable_3d=${EXPECT_ENABLE_3D}"
echo "[libero-geoeffect-paper] geometry_sidecar_required=${REQUIRE_GEOMETRY}"
echo "[libero-geoeffect-paper] init=raw-flux2+libero-action-dit resume=null"
echo "[libero-geoeffect-paper] baseline=${RELEASE_MODEL} (comparison only)"
echo "[libero-geoeffect-paper] epochs=${NUM_EPOCHS} expected_steps=${EXPECTED_STEPS} global_batch=80"
echo "[libero-geoeffect-paper] augmentation=published+geometry-synchronized loss_weight=${LOSS_WEIGHT}"
if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-geoeffect-paper] preflight passed; training skipped"
  exit 0
fi
if [[ -s "${FINAL_CHECKPOINT}" ]]; then
  echo "[libero-geoeffect-paper] reuse completed checkpoint=${FINAL_CHECKPOINT}"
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
      "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}" \
      "${GEOMETRY_OVERRIDES[@]}" \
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
  echo "[libero-geoeffect-paper:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress:-initializing}"
done
status=0
wait "${train_pid}" || status=$?
if (( status != 0 )); then
  tail -n 220 "${TRAIN_LOG}" >&2 || true
  fail "training exited status=${status}; inspect ${TRAIN_LOG}"
fi
[[ -s "${FINAL_CHECKPOINT}" ]] || fail "training returned without ${FINAL_CHECKPOINT}"
[[ -s "${RUN_ROOT}/checkpoints/state/${FINAL_TAG}/trainer_state.json" ]] \
  || fail "missing final resumable state"

cat >"${RUN_ROOT}/run_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
method_variant=${METHOD_VARIANT}
enable_3d=${EXPECT_ENABLE_3D}
geometry_sidecar_required=${REQUIRE_GEOMETRY}
initialization=raw_flux2_plus_libero_action_dit
resume=null
num_epochs=${NUM_EPOCHS}
global_batch=80
optimizer_steps=${EXPECTED_STEPS}
loss_weight=${LOSS_WEIGHT}
imagewam_release_baseline=${RELEASE_MODEL}
checkpoint=${FINAL_CHECKPOINT}
EOF
echo "[libero-geoeffect-paper] complete checkpoint=${FINAL_CHECKPOINT}"
