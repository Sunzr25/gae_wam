#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

imagewam_require_env DATA_ROOT
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_QWEN3_MODEL_SPEC

GPU_PER_NODE="${GPU_PER_NODE:-1}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"

DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"

imagewam_print_config GPU_PER_NODE DATA_ROOT FLUX2_SRC FLUX2_QWEN3_MODEL_SPEC QWEN_CACHE_DIR

imagewam_run torchrun --standalone --nproc_per_node="${GPU_PER_NODE}" \
  scripts/flux2/precompute_flux2_qwen3_embeds.py \
  task=libero_flux2_klein_4b_base_imagewam \
  qwen_cache_batch_size="${QWEN_CACHE_BATCH_SIZE:-16}" \
  qwen_cache_save_workers="${QWEN_CACHE_SAVE_WORKERS:-4}" \
  qwen_cache_overwrite="${QWEN_CACHE_OVERWRITE:-false}" \
  model.variant=klein-base-4b \
  model.qwen3_model_spec="${FLUX2_QWEN3_MODEL_SPEC}" \
  flux2_qwen3_model_spec="${FLUX2_QWEN3_MODEL_SPEC}" \
  "data.train.dataset_dirs=${DATASET_DIRS}" \
  data.train.qwen_text_cache_dir="${QWEN_CACHE_DIR}" \
  data.train.qwen_context_len=512 \
  data.train.qwen_text_cache_format=qwen3_flux2
