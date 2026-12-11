#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export REPO_ROOT
export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

export FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"

export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
export GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
export CKPT_PATH="${CKPT_PATH:-${OUTPUT_ROOT}/target3d/libero/j1-libero-v23-seed42-r4/checkpoints/weights/step_030000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${OUTPUT_ROOT}/target3d/libero/j1-libero-v23-seed42-r4/dataset_stats.json}"

export TASK="${TASK:-libero_flux2_klein_4b_target3d_imagewam}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export NUM_TRIALS="${NUM_TRIALS:-1}"
export MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
export CHUNK_SIZE="${CHUNK_SIZE:-1}"
export TASK_SUITE_NAMES="${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
export ACTION_HORIZON="${ACTION_HORIZON:-16}"
export REPLAN_STEPS="${REPLAN_STEPS:-12}"


export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

EVAL_RUN_ID="${EVAL_RUN_ID:-r4-step30k-pilot-$(date -u +%Y%m%d_%H%M%S)}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-${REPO_ROOT}/evaluate_results/target3d_r4_libero/${EVAL_RUN_ID}}"

printf '[target3d-eval] checkpoint=%s\n' "${CKPT_PATH}"
printf '[target3d-eval] trials_per_task=%s output=%s\n' \
  "${NUM_TRIALS}" "${EVAL_OUTPUT_DIR}"

if [[ "${MUJOCO_GL}" == "osmesa" || "${PYOPENGL_PLATFORM}" == "osmesa" ]]; then
  "${PYTHON_BIN}" - <<'PY'
import ctypes.util

library = ctypes.util.find_library("OSMesa")
if library is None:
    raise SystemExit(
        "OSMesa is not discoverable. Install Ubuntu package libosmesa6 "
        "before starting LIBERO evaluation."
    )
print(f"[target3d-eval] OSMesa={library}")
PY
fi

exec bash "${SCRIPT_DIR}/run_target3d_j4_retry_eval.sh" \
  EVALUATION.output_dir="${EVAL_OUTPUT_DIR}" \
  EVALUATION.mask_provider=none \
  EVALUATION.visualize_future_video=false \
  "$@"
