#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
RUN_ID="${GEOPROOF_RUN_ID:-robotwin-geoproof-fourway-s500-seed42-r1}"
OUTPUT_ROOT="${GEOPROOF_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoproof}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"

STEP_TAG="step_000500"
TASKS="adjust_bottle,beat_block_hammer,handover_block,open_microwave,scan_object"
EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES:-5}"
EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"

IMAGE_RUN="${RUN_ROOT}/imagewam"
MASK_RUN="${RUN_ROOT}/mask_imagewam"
TARGET_RUN="${RUN_ROOT}/target3d_v54_imagewam"

fail() {
  echo "[robotwin-geoproof-first3:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "this entrypoint requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH


PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" - <<'PY'
from gae_wam.datasets.lerobot.processors.imagewam_processor import ImageWAMProcessor
from gae_wam.utils.logging_config import get_logger

assert callable(get_logger)
assert ImageWAMProcessor is not None
print("[robotwin-geoproof-first3] policy import preflight: PASS")
PY

for path in \
  "${DATASET_STATS}" \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${TARGET_RUN}/checkpoints/weights/${STEP_TAG}.pt"; do
  [[ -f "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

mkdir -p "${RUN_ROOT}/logs"


FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${RUN_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"
echo "[robotwin-geoproof-first3] ffmpeg=${FFMPEG_BIN}"

run_eval() {
  local label="$1"
  local task_config="$2"
  local checkpoint="$3"
  local gpu_pair="$4"
  local log_path="${RUN_ROOT}/logs/closed_loop_${label}.log"

  echo "[robotwin-geoproof-first3] start ${label} gpus=${gpu_pair} log=${log_path}"
  env \
    TASK="${task_config}" \
    USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${checkpoint}" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=2 \
    MAX_TASKS_PER_GPU=1 \
    PHASES='[clean]' \
    EVAL_NUM_EPISODES="${EVAL_NUM_EPISODES}" \
    ACTION_HORIZON=16 \
    REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_pair}" \
      "EVALUATION.task_name='${TASKS}'" \
      "EVALUATION.output_dir=${RUN_ROOT}/closed_loop_${label}" \
      "EVALUATION.num_inference_steps=${EVAL_INFERENCE_STEPS}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=42" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log_path}" 2>&1
}

run_eval imagewam \
  robotwin_flux2_klein_4b_matched_clean_imagewam \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  '[0,1]' &
pid_imagewam=$!

run_eval mask_imagewam \
  robotwin_flux2_klein_4b_mask_clean_imagewam \
  "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  '[2,3]' &
pid_mask=$!

run_eval target3d_v54_imagewam \
  robotwin_flux2_klein_4b_target3d_v54_geometry_contrast_imagewam \
  "${TARGET_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  '[4,5]' &
pid_target=$!

failed=0
for pid in "${pid_imagewam}" "${pid_mask}" "${pid_target}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done

if (( failed != 0 )); then
  fail "one or more evaluations failed; inspect ${RUN_ROOT}/logs/closed_loop_*.log"
fi

echo "[robotwin-geoproof-first3:done] all three closed-loop evaluations completed"
