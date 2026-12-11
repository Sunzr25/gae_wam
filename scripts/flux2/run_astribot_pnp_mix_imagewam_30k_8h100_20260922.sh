#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-preflight}"
case "$MODE" in preflight|train) ;; *) echo 'Use preflight or train [--accept-unlabelled]' >&2; exit 2 ;; esac
[[ $# -le 2 ]] || { echo 'Unexpected arguments' >&2; exit 2; }
ACCEPT=()
if [[ $# -eq 2 ]]; then
  [[ "$2" == --accept-unlabelled ]] || { echo 'Unknown argument' >&2; exit 2; }
  ACCEPT=(--accept-unlabelled)
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PACKET="$REPO/artifacts/astribot_pnp_mix_20260922_r2"
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_PARENT=/data/user/mask3dimagewam/runs/astribot-pnp-mix-30k-20260922
export ASTRIBOT_RUN_DIR="$RUN_PARENT/pnp-mix-imagewam-s30000-seed42-r1"
export ASTRIBOT_PREPARED_ROOT=/tmp/astribot-pnp-preflight-not-created
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
export PYTHONPATH="$PACKET/code:$PACKET/code/src:$FLUX/src:$FLUX"
cd "$PACKET/code"
TOOL=scripts/analysis/prepare_astribot_pnp_mix_20260922.py
[[ -w "$RUN_PARENT" ]] || { echo "Not writable: $RUN_PARENT" >&2; exit 2; }
[[ ! -e "$ASTRIBOT_RUN_DIR" ]] || { echo "Refusing overwrite/resume: $ASTRIBOT_RUN_DIR" >&2; exit 2; }
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" preflight --packet "$PACKET" "${ACCEPT[@]}"
if [[ "$MODE" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "$PYTHON" scripts/flux2/train_astribot_pnp_mix_20260922.py \
    --config-path "$PACKET/configs" --config-name train --cfg job --resolve
  echo '[preflight] CPU/config PASS. No training; successful demonstrations NOT individually certified.'
  exit 0
fi

CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" launch-check --packet "$PACKET" "${ACCEPT[@]}"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==8 and all("H100" in torch.cuda.get_device_name(i) for i in range(8)), "Allocate exactly eight H100 GPUs"'
ASTRIBOT_PREPARED_ROOT="$(mktemp -d "${ASTRIBOT_CACHE_BASE:-/tmp}/astribot-pnp-imagewam-XXXXXXXX")"
export ASTRIBOT_PREPARED_ROOT
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" materialize --packet "$PACKET" --run "$ASTRIBOT_RUN_DIR"
cd "$ASTRIBOT_RUN_DIR/code"
export PYTHONPATH="$PWD:$PWD/src:$FLUX/src:$FLUX"
export XDG_CACHE_HOME="$ASTRIBOT_PREPARED_ROOT/.cache" HF_HOME="$ASTRIBOT_PREPARED_ROOT/.cache/huggingface"
export TORCH_EXTENSIONS_DIR="$ASTRIBOT_PREPARED_ROOT/.cache/torch_extensions"
export TRITON_CACHE_DIR="$ASTRIBOT_PREPARED_ROOT/.cache/triton" MPLCONFIGDIR="$ASTRIBOT_PREPARED_ROOT/.cache/matplotlib"
export IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT
exec > >(tee "$ASTRIBOT_RUN_DIR/logs/train-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
echo '[launch] PnP ImageWAM; 30k/global64/Qwen512; original per-episode prompts; final weights only'
echo '[quality] Explicit unlabelled-demo protocol: numeric/header audit passed; full RGB decoding next. Not all-success certification.'
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" cache --packet "$PACKET" --run "$ASTRIBOT_RUN_DIR" --output "$ASTRIBOT_PREPARED_ROOT"

LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 "$PYTHON" scripts/flux2/precompute_flux2_qwen3_embeds.py \
  --config-path "$ASTRIBOT_RUN_DIR/launch_config" --config-name train
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TOOL" qwen-check --run "$ASTRIBOT_RUN_DIR"
exec "$PYTHON" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port "${MASTER_PORT:-29589}" \
  scripts/flux2/train_astribot_pnp_mix_20260922.py \
  --config-path "$ASTRIBOT_RUN_DIR/launch_config" --config-name train
