#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export REPO_ROOT
export DATA_ROOT="/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
export OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
export MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
export PYTHON_BIN="/data/user/mask3dimagewam/.target3d_venv/bin/python"

export FLUX2_SRC="/data/user/gae_wam/ImageWAM/third_party/flux2"
export FLUX2_MODEL_PATH="/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
export FLUX2_AE_MODEL_PATH="/data/user/gae_wam/ImageWAM/checkpoints/flux2/FLUX.2-dev/ae.safetensors"

export PAIR_ID="maskwam-imagewam-pair-s500-seed42-r1"
export PAIR_ROOT="${OUTPUT_ROOT}/mask_imagewam/matched_short/${PAIR_ID}"
export NUM_GPUS=8
export STEPS=500
export SEED=42
export MODE="train_and_audit"
export ZERO_STAGE=1
export EVAL_SAMPLES=16
export EVAL_INFERENCE_STEPS=10
export MIN_FREE_GIB=100

export MASK_SIDECAR_DIR="${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged"
export GEOMETRY_SIDECAR_DIR="${DATA_ROOT}/libero_target_geometry_v1_pseudo"
export QWEN_CACHE_DIR="${DATA_ROOT}/flux2_qwen3_cache_4b_len512"
export ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt"
export BASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt"
export DATASET_STATS="${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/dataset_stats.json"


export DRY_RUN=false
export GEOALIGN_DRY_RUN=false

cd "${REPO_ROOT}"
echo "[fixed-submit] RGB/Mask baselines=${PAIR_ROOT}"
echo "[fixed-submit] training Mask+GeoAlign on ${NUM_GPUS} GPUs for ${STEPS} steps"
exec bash "${SCRIPT_DIR}/run_mask_geoalign_against_existing_pair_8gpu.sh"
