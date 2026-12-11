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
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
GEOEFFECT_RUN_ROOT="${GEOEFFECT_RUN_ROOT:-/data/user/gae_wam/ImageWAM/runs/geoeffect/libero_weight_sweeps}"
SWEEP_ID="${SWEEP_ID:-libero-geoeffect-lw001-002-005-s${STEPS}-seed${SEED}-$(date -u +%Y%m%d_%H%M%S)}"
SWEEP_ROOT="${GEOEFFECT_RUN_ROOT}/${SWEEP_ID}"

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

LABELS=(w0p01 w0p02 w0p05)
WEIGHTS=(0.01 0.02 0.05)
TASK="libero_flux2_klein_4b_geoeffect_screen_imagewam"

fail() {
  echo "[libero-geoeffect-lw:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" "${ACTION_INIT}" \
  "${BASE_CHECKPOINT}" "${DATASET_STATS}" \
  "${MASK_SIDECAR_DIR}/manifest.json" "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p "${GEOEFFECT_RUN_ROOT}"
available_kib="$(df -Pk "${GEOEFFECT_RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${available_kib}" =~ ^[0-9]+$ ]] || fail "cannot read shared-disk capacity"
(( available_kib >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free, found $((available_kib / 1024 / 1024)) GiB"

mkdir -p "${SWEEP_ROOT}/logs" "${SWEEP_ROOT}/audit"
exec > >(tee -a "${SWEEP_ROOT}/launcher.log") 2>&1

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav

echo "[libero-geoeffect-lw] sweep_id=${SWEEP_ID}"
echo "[libero-geoeffect-lw] weights=${WEIGHTS[*]}"
echo "[libero-geoeffect-lw] initialization=${BASE_CHECKPOINT}"
echo "[libero-geoeffect-lw] steps=${STEPS} seed=${SEED} global_batch=48"

"${PYTHON_BIN}" - <<'PY'
from pathlib import Path

from hydra import compose, initialize_config_dir

with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
    configs = [
        compose(
            config_name="train",
            overrides=[
                "task=libero_flux2_klein_4b_geoeffect_screen_imagewam",
                f"model.geometric_effect.loss_weight={weight}",
            ],
        )
        for weight in (0.01, 0.02, 0.05)
    ]
for expected, cfg in zip((0.01, 0.02, 0.05), configs):
    assert cfg.model.mask_enabled is False
    assert cfg.model.geometric_effect.enabled is True
    assert cfg.model.geometric_effect.teacher.enable_3d is True
    assert float(cfg.model.geometric_effect.loss_weight) == expected
    assert cfg.data.train.processor.mask_required is True
    assert cfg.data.train.processor.geometry_required is True
print("[libero-geoeffect-lw] resolved-config contract: PASS")
PY

TEACHER_REPORT="${SWEEP_ROOT}/audit/teacher_quality.json"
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
    2>&1 | tee "${SWEEP_ROOT}/logs/teacher_audit.log"

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-geoeffect-lw] preflight and teacher audit passed; training skipped"
  exit 0
fi

DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"

run_arm() {
  local label="$1"
  local weight="$2"
  local run_dir="${SWEEP_ROOT}/${label}"
  local checkpoint="${run_dir}/checkpoints/weights/${STEP_TAG}.pt"
  local log="${SWEEP_ROOT}/logs/train_${label}.log"
  if [[ -s "${checkpoint}" ]]; then
    echo "[libero-geoeffect-lw] reuse ${label}: ${checkpoint}"
    return
  fi
  mkdir -p "${run_dir}"
  echo "[libero-geoeffect-lw] train arm=${label} weight=${weight} log=${log}"
  (
    TASK="${TASK}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "model.flux2_src_path=${FLUX2_SRC}" \
        "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
        "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
        "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}" \
        "model.action_dit_pretrained_path=${ACTION_INIT}" \
        "model.geometric_effect.loss_weight=${weight}" \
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
    progress="$(grep -oE "step=[0-9]+/${STEPS}" "${log}" | tail -n 1 || true)"
    echo "[libero-geoeffect-lw:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) arm=${label} ${progress:-initializing}"
  done
  local status=0
  wait "${pid}" || status=$?
  if (( status != 0 )); then
    tail -n 180 "${log}" >&2 || true
    fail "arm=${label} exited status=${status}; inspect ${log}"
  fi
  [[ -s "${checkpoint}" ]] || fail "arm=${label} returned without ${checkpoint}"
  printf 'status=completed\nweight=%s\ncheckpoint=%s\n' \
    "${weight}" "${checkpoint}" > "${run_dir}/run_status.txt"
}

for index in "${!LABELS[@]}"; do
  run_arm "${LABELS[${index}]}" "${WEIGHTS[${index}]}"
done

printf 'status=completed\nfinished_at=%s\nsweep_id=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${SWEEP_ID}" > "${SWEEP_ROOT}/run_status.txt"
echo "[libero-geoeffect-lw] training complete: ${SWEEP_ROOT}"
