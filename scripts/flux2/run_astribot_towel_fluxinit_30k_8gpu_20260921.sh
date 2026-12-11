#!/usr/bin/env bash

set -euo pipefail
umask 022
METHOD="${1:-}"
MODE="${2:-preflight}"
case "${METHOD}" in imagewam|geoeffect) ;; *) echo 'Usage: bash launcher.sh imagewam|geoeffect preflight|train' >&2; exit 2 ;; esac
case "${MODE}" in preflight|train) ;; *) echo 'Only preflight/train: final-only jobs have no resumable state' >&2; exit 2 ;; esac
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PACKET="${REPO_ROOT}/artifacts/astribot_towel_fluxinit_20260921_r1"
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_PARENT=/data/user/mask3dimagewam/runs/astribot-towel-fluxinit-30k-20260921
export ASTRIBOT_RUN_DIR="${RUN_PARENT}/fold_towel-${METHOD}-s30000-seed42-r1"
export ASTRIBOT_PREPARED_ROOT=/tmp/astribot-towel-fluxinit-preflight-not-created
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="${PACKET}/code:${PACKET}/code/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
cd "${PACKET}/code"
[[ -r "${PACKET}/configs/${METHOD}.yaml" && -w "${RUN_PARENT}" ]] || { echo 'Packet must be readable and new run parent writable by platform UID' >&2; exit 2; }
[[ ! -e "${ASTRIBOT_RUN_DIR}" ]] || { echo "Refusing overwrite/resume: ${ASTRIBOT_RUN_DIR}" >&2; exit 2; }
CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/analysis/prepare_astribot_towel_fluxinit_20260921.py check --packet "${PACKET}" --method "${METHOD}"
if [[ "${MODE}" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/flux2/train_astribot_towel_fluxinit.py \
    --config-path "${PACKET}/configs" --config-name "${METHOD}" --cfg job --resolve
  echo '[preflight] PASS; 30k/global64/seed42, final checkpoint only; NO training started'
  exit 0
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.device_count()==8, "Requires a dedicated single-node eight-GPU allocation"'
export ASTRIBOT_PREPARED_ROOT
ASTRIBOT_PREPARED_ROOT="$(mktemp -d "${ASTRIBOT_CACHE_BASE:-/tmp}/astribot-towel-${METHOD}-XXXXXXXX")"
CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/analysis/prepare_astribot_towel_fluxinit_20260921.py materialize \
  --packet "${PACKET}" --method "${METHOD}" --output "${ASTRIBOT_RUN_DIR}"
cd "${ASTRIBOT_RUN_DIR}/code"
export PYTHONPATH="${PWD}:${PWD}/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export XDG_CACHE_HOME="${ASTRIBOT_PREPARED_ROOT}/.cache" HF_HOME="${ASTRIBOT_PREPARED_ROOT}/.cache/huggingface"
export TORCH_EXTENSIONS_DIR="${ASTRIBOT_PREPARED_ROOT}/.cache/torch_extensions"
export TRITON_CACHE_DIR="${ASTRIBOT_PREPARED_ROOT}/.cache/triton" MPLCONFIGDIR="${ASTRIBOT_PREPARED_ROOT}/.cache/matplotlib"
export IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT
exec > >(tee "${ASTRIBOT_RUN_DIR}/logs/train-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
echo "[launch] fold_towel/${METHOD}; initialization-only retrain; 30k; final weights only; cache=${ASTRIBOT_PREPARED_ROOT}"
CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/analysis/prepare_astribot_towel_fluxinit_20260921.py cache \
  --packet "${PACKET}" --method "${METHOD}" --output "${ASTRIBOT_PREPARED_ROOT}"
exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port "${MASTER_PORT:-29583}" \
  scripts/flux2/train_astribot_towel_fluxinit.py \
  --config-path "${ASTRIBOT_RUN_DIR}/launch_config" --config-name train
