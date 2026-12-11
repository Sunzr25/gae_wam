#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

SUITE="libero_pro"
CONFIG_NAME="sim_libero_omnigen2"
FLUX2_VARIANT="${FLUX2_VARIANT:-4b}"
TASK="${TASK:-libero_flux2_klein_${FLUX2_VARIANT}_base_imagewam}"
LIBERO_PRO_DIR="${LIBERO_PRO_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO}"
LIBERO_PRO_CONFIG_DIR="${LIBERO_PRO_CONFIG_DIR:-/data/user/mask3dimagewam/.liberopro_imagewam}"
LIBERO_PRO_TASK_FILE="${LIBERO_PRO_TASK_FILE:-${REPO_ROOT}/configs/eval/libero_pro_official160_tasks.list}"

imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_AE_MODEL_PATH
imagewam_require_env FLUX2_MODEL_PATH
imagewam_ckpt_from_exp
imagewam_require_env CKPT_PATH
imagewam_require_env DATASET_STATS_PATH

[[ -d "${LIBERO_PRO_DIR}/liberopro/liberopro" ]] \
  || { echo "LIBERO-Pro is not installed: ${LIBERO_PRO_DIR}" >&2; exit 2; }
[[ -s "${LIBERO_PRO_CONFIG_DIR}/config.yaml" ]] \
  || { echo "LIBERO-Pro config is missing: ${LIBERO_PRO_CONFIG_DIR}/config.yaml" >&2; exit 2; }
[[ -s "${LIBERO_PRO_TASK_FILE}" ]] \
  || { echo "LIBERO-Pro task file is missing: ${LIBERO_PRO_TASK_FILE}" >&2; exit 2; }

FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-Qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-}"
export LIBERO_BENCHMARK_PROVIDER=liberopro
export LIBERO_CONFIG_PATH="${LIBERO_PRO_CONFIG_DIR}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}:${LIBERO_PRO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export WORKER_PYTHONPATH="${PYTHONPATH}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN:-$(command -v python)}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-}"
export LIBERO_WORKER_ENV_SOURCE
imagewam_prepare_eval_ckpt

COMMON=(
  --config-name "${CONFIG_NAME}"
  task="${TASK}"
  ckpt="${CKPT_PATH}"
  EVALUATION.dataset_stats_path="${DATASET_STATS_PATH}"
  model.flux2_src_path="${FLUX2_SRC}"
  model.flux2_model_path="${FLUX2_MODEL_PATH}"
  model.ae_model_path="${FLUX2_AE_MODEL_PATH}"
  model.variant="klein-base-${FLUX2_VARIANT}"
  model.qwen3_model_spec="${FLUX2_QWEN3_MODEL_SPEC}"
  model.load_text_encoder=true
  model.pack_proprio_after_text=true
  model.proprio_dim="${PROPRIO_DIM:-8}"
  data.train.qwen_context_len="${QWEN_CONTEXT_LEN:-512}"
  data.train.qwen_text_cache_format=qwen3_flux2
  MULTIRUN.num_gpus="${NUM_GPUS:-8}"
  MULTIRUN.max_tasks_per_gpu="${MAX_TASKS_PER_GPU:-1}"
  MULTIRUN.chunk_size="${CHUNK_SIZE:-1}"
  MULTIRUN.task_file="${LIBERO_PRO_TASK_FILE}"
  EVALUATION.num_trials="${NUM_TRIALS:-50}"
  EVALUATION.trial_start="${TRIAL_START:-0}"
  EVALUATION.action_horizon="${ACTION_HORIZON:-16}"
  EVALUATION.replan_steps="${REPLAN_STEPS:-12}"
  EVALUATION.mask_provider=none
  EVALUATION.save_rollout_video="${SAVE_ROLLOUT_VIDEO:-false}"
  EVALUATION.visualize_future_video=false
  ++EVALUATION.action_mode=baseline
)

if [[ -n "${QWEN_CACHE_DIR}" ]]; then
  COMMON+=(data.train.qwen_text_cache_dir="${QWEN_CACHE_DIR}")
fi

imagewam_print_config \
  SUITE TASK CKPT_PATH DATASET_STATS_PATH LIBERO_PRO_DIR LIBERO_CONFIG_PATH \
  LIBERO_PRO_TASK_FILE FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH
imagewam_run imagewam_python experiments/libero/run_libero_manager.py "${COMMON[@]}" "$@"
