#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS=8
STEPS=2500
SEED=42
ZERO_STAGE=1
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero}"
SCREEN_ID="${SCREEN_ID:-libero-geoeffect-screen-s2500-seed42-$(date -u +%Y%m%d_%H%M%S)}"
SCREEN_ROOT="${GEOEFFECT_RUN_ROOT}/${SCREEN_ID}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"

BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${BASE_RUN}/checkpoints/weights/step_030000.pt}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"
TEACHER_SAMPLES="${TEACHER_SAMPLES:-4096}"
TEACHER_BATCH_SIZE="${TEACHER_BATCH_SIZE:-64}"
MIN_FREE_GIB="${MIN_FREE_GIB:-40}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"

fail() {
  echo "[libero-geoeffect:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "PREFLIGHT_ONLY must be true or false" ;;
esac
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"

for path in \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" \
  "${ACTION_INIT}" \
  "${BASE_CHECKPOINT}" \
  "${DATASET_STATS}" \
  "${MASK_SIDECAR_DIR}/manifest.json" \
  "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] \
    || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p "${GEOEFFECT_RUN_ROOT}"
available_kib="$(df -Pk "${GEOEFFECT_RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read shared-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

mkdir -p "${SCREEN_ROOT}/logs" "${SCREEN_ROOT}/audit"
exec > >(tee -a "${SCREEN_ROOT}/launcher.log") 2>&1

export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav

echo "[libero-geoeffect] screen_id=${SCREEN_ID}"
echo "[libero-geoeffect] contract=mask-free-input/mask-free-output/training-only-teacher"
echo "[libero-geoeffect] initialization=${BASE_CHECKPOINT}"
echo "[libero-geoeffect] steps=${STEPS} seed=${SEED} global_batch=48"

TASKS=(
  libero_flux2_klein_4b_geoeffect_screen_base_imagewam
  libero_flux2_klein_4b_geoeffect_2d_screen_imagewam
  libero_flux2_klein_4b_geoeffect_screen_imagewam
)
LIBERO_GEOEFFECT_TASKS="$(IFS=,; echo "${TASKS[*]}")" \
  "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

from hydra import compose, initialize_config_dir

tasks = os.environ["LIBERO_GEOEFFECT_TASKS"].split(",")
with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
    configs = {
        task: compose(config_name="train", overrides=[f"task={task}"])
        for task in tasks
    }

baseline, control_2d, method = (configs[task] for task in tasks)
for task, cfg in configs.items():
    assert cfg.model.get("mask_enabled", False) is False, task
    assert cfg.model.get("loss", {}).get("lambda_mask") is None, task
    assert cfg.data.train.processor.mask_required is True, task
    assert cfg.data.train.processor.geometry_required is True, task
    assert cfg.max_steps == 2500 and cfg.save_every == 2500, task
assert not baseline.model.get("geometric_effect", {}).get("enabled", False)
assert control_2d.model.geometric_effect.enabled is True
assert control_2d.model.geometric_effect.teacher.enable_3d is False
assert method.model.geometric_effect.enabled is True
assert method.model.geometric_effect.teacher.enable_3d is True
assert method.model.geometric_effect.teacher.three_d_cycle_consistency_scale == 0.20
assert method.model.geometric_effect.teacher.three_d_cycle_min_confidence == 0.10
print("[libero-geoeffect] resolved-config contract: PASS")
PY

TEACHER_REPORT="${SCREEN_ROOT}/audit/teacher_quality.json"
echo "[libero-geoeffect] auditing exact 2D+3D teacher: ${TEACHER_REPORT}"
VISIBLE_DEVICE_LIST="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
AUDIT_GPU="${VISIBLE_DEVICE_LIST%%,*}"
CUDA_VISIBLE_DEVICES="${AUDIT_GPU}" \
  "${PYTHON_BIN}" scripts/analysis/audit_libero_geoeffect_teacher.py \
    --mask-sidecar-dir "${MASK_SIDECAR_DIR}" \
    --geometry-sidecar-dir "${GEOMETRY_SIDECAR_DIR}" \
    --output "${TEACHER_REPORT}" \
    --sample-count "${TEACHER_SAMPLES}" \
    --batch-size "${TEACHER_BATCH_SIZE}" \
    --sample-seed 20260822 \
    --cycle-scale 0.20 \
    --cycle-min-confidence 0.10 \
    --cycle-min-views 2 \
    --min-2d-pair-valid 0.50 \
    --min-3d-pair-valid 0.20 \
    --min-3d-mean-confidence 0.05 \
    --min-2d-nontrivial 0.20 \
    --min-3d-nontrivial 0.10 \
    --max-3d-p99-m 0.75 \
    2>&1 | tee "${SCREEN_ROOT}/logs/teacher_audit.log"

SMOKE_SAMPLE_INDEX="$(
  "${PYTHON_BIN}" - "${TEACHER_REPORT}" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
examples = report.get("examples", {}).get("valid_3d", [])
if not examples:
    raise SystemExit("teacher audit produced no cycle-consistent 3D example")
print(int(examples[0]["sample_index"]))
PY
)"
BACKWARD_REPORT="${SCREEN_ROOT}/audit/real_batch_backward.json"
echo "[libero-geoeffect] real-batch mask-free backward sample=${SMOKE_SAMPLE_INDEX}"
CUDA_VISIBLE_DEVICES="${AUDIT_GPU}" \
  "${PYTHON_BIN}" scripts/analysis/diagnose_libero_geoeffect_backward.py \
    --dataset-root "${DATA_ROOT}/libero_spatial_no_noops_lerobot" \
    --dataset-root "${DATA_ROOT}/libero_object_no_noops_lerobot" \
    --dataset-root "${DATA_ROOT}/libero_goal_no_noops_lerobot" \
    --dataset-root "${DATA_ROOT}/libero_10_no_noops_lerobot" \
    --mask-root "${MASK_SIDECAR_DIR}" \
    --geometry-root "${GEOMETRY_SIDECAR_DIR}" \
    --qwen-cache "${QWEN_CACHE_DIR}" \
    --dataset-stats "${DATASET_STATS}" \
    --flux2-src "${FLUX2_SRC}" \
    --flux2-model "${FLUX2_MODEL_PATH}" \
    --ae-model "${FLUX2_AE_MODEL_PATH}" \
    --qwen-model "${FLUX2_QWEN3_MODEL_SPEC}" \
    --action-init "${ACTION_INIT}" \
    --base-checkpoint "${BASE_CHECKPOINT}" \
    --sample-index "${SMOKE_SAMPLE_INDEX}" \
    --output "${BACKWARD_REPORT}" \
    2>&1 | tee "${SCREEN_ROOT}/logs/real_batch_backward.log"

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-geoeffect] preflight and teacher audit passed; training skipped"
  exit 0
fi

DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
STEP_TAG="step_002500"

run_arm() {
  local label="$1"
  local task="$2"
  local run_dir="${SCREEN_ROOT}/${label}"
  local checkpoint="${run_dir}/checkpoints/weights/${STEP_TAG}.pt"
  local log="${SCREEN_ROOT}/logs/train_${label}.log"
  if [[ -s "${checkpoint}" ]]; then
    echo "[libero-geoeffect] reuse ${label}: ${checkpoint}"
    return
  fi
  mkdir -p "${run_dir}"
  echo "[libero-geoeffect] train arm=${label} task=${task} log=${log}"
  (
    TASK="${task}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "model.flux2_src_path=${FLUX2_SRC}" \
        "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
        "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
        "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}" \
        "model.action_dit_pretrained_path=${ACTION_INIT}" \
        "data.train.dataset_dirs=${DATASET_DIRS}" \
        "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
        "data.train.pretrained_norm_stats=${DATASET_STATS}" \
        "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}" \
        "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}" \
        "batch_size=6" \
        "gradient_accumulation_steps=1" \
        "max_steps=${STEPS}" \
        "save_every=${STEPS}" \
        "eval_every=0" \
        "keep_latest_state_only=true" \
        "save_training_state=false" \
        "seed=${SEED}" \
        "resume=${BASE_CHECKPOINT}" \
        "output_dir=${run_dir}" \
        "wandb.enabled=false" \
        "tensorboard.enabled=false"
  ) >"${log}" 2>&1 &
  local pid=$!
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 60
    local progress
    progress="$(grep -oE 'step=[0-9]+/2500' "${log}" | tail -n 1 || true)"
    echo "[libero-geoeffect:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${label} ${progress:-initializing}"
  done
  local status=0
  wait "${pid}" || status=$?
  if (( status != 0 )); then
    tail -n 180 "${log}" >&2 || true
    fail "arm=${label} exited status=${status}; inspect ${log}"
  fi
  [[ -s "${checkpoint}" ]] \
    || fail "arm=${label} returned without ${checkpoint}"
}

run_arm imagewam "${TASKS[0]}"
run_arm geoeffect_2d "${TASKS[1]}"
run_arm geoeffect_2d3d "${TASKS[2]}"

cat >"${SCREEN_ROOT}/run_status.txt" <<EOF
status=completed
screen_id=${SCREEN_ID}
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
teacher_report=${TEACHER_REPORT}
imagewam_checkpoint=${SCREEN_ROOT}/gae_wam/checkpoints/weights/${STEP_TAG}.pt
geoeffect_2d_checkpoint=${SCREEN_ROOT}/geoeffect_2d/checkpoints/weights/${STEP_TAG}.pt
geoeffect_2d3d_checkpoint=${SCREEN_ROOT}/geoeffect_2d3d/checkpoints/weights/${STEP_TAG}.pt
EOF

echo "[libero-geoeffect] training complete: ${SCREEN_ROOT}"
