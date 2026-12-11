#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

RUN_ID="${RUN_ID:-libero-imagewam-paper-repro-e10-seed42-r1}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/user/gae_wam/ImageWAM/runs/${RUN_ID}}"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
export FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
export RUN_ID
export LOG_FILE="${LOG_FILE:-${OUTPUT_DIR}/launcher.log}"
export WANDB_ENABLED=false
export TENSORBOARD_ENABLED=false

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

exec bash scripts/flux2/run_train_flux2_libero_8gpu_starflow.sh \
  output_dir="${OUTPUT_DIR}" \
  batch_size=10 \
  gradient_accumulation_steps=1 \
  num_epochs=10 \
  max_steps=null \
  learning_rate=1.0e-4 \
  warmup_steps=null \
  lr_scheduler_type=cosine \
  weight_decay=1.0e-2 \
  mixed_precision=bf16 \
  save_every=1000 \
  eval_every=100 \
  eval_num_samples=8 \
  keep_latest_state_only=true \
  save_training_state=true \
  seed=42 \
  resume=null \
  wandb.enabled=false \
  tensorboard.enabled=false
