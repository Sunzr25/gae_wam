#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
export TASK="${TASK:-libero_flux2_klein_4b_target3d_v5_matched_base_imagewam}"
export RUN_ID="${RUN_ID:-target3d-v5-matched-base-libero-formal-s42-r1}"
export SEED="${SEED:-42}"
export MAX_STEPS="${MAX_STEPS:-30000}"
export RESUME="${RESUME:-null}"
export ZERO_STAGE="${ZERO_STAGE:-1}"
export SAVE_EVERY="${SAVE_EVERY:-2000}"
export EVAL_EVERY="${EVAL_EVERY:-0}"
export EXPERIMENT_GROUP="${EXPERIMENT_GROUP:-target3d-libero}"
export WANDB_ENABLED="${WANDB_ENABLED:-false}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TENSORBOARD_ENABLED="${TENSORBOARD_ENABLED:-false}"
export REQUIRE_PSEUDO_DEPTH="${REQUIRE_PSEUDO_DEPTH:-true}"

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
export PRETRAINED_NORM_STATS="${PRETRAINED_NORM_STATS:-${OUTPUT_ROOT}/target3d/libero/warmup100-libero-target3d-no-pseudo-20260728/dataset_stats.json}"
export LIBERO_SPATIAL_DIR="${LIBERO_SPATIAL_DIR:-${DATA_ROOT}/libero_spatial_no_noops_lerobot}"
export LIBERO_OBJECT_DIR="${LIBERO_OBJECT_DIR:-${DATA_ROOT}/libero_object_no_noops_lerobot}"
export LIBERO_GOAL_DIR="${LIBERO_GOAL_DIR:-${DATA_ROOT}/libero_goal_no_noops_lerobot}"
export LIBERO_10_DIR="${LIBERO_10_DIR:-${DATA_ROOT}/libero_10_no_noops_lerobot}"

export MIN_OUTPUT_FREE_GB="${MIN_OUTPUT_FREE_GB:-500}"
export OUTPUT_WRITE_PROBE_MB="${OUTPUT_WRITE_PROBE_MB:-64}"

cd "${REPO_ROOT}"
exec bash "${SCRIPT_DIR}/run_target3d_v5_matched_base_libero.sh" "$@"
