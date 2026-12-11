#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
RUN=/data/user/mask3dimagewam/runs/robotwin-realclean8-probe-20260908-r2
DATA=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
STAGE=/tmp/robotwin-realclean8-20260908.FeyNKF
[[ ! -e "$RUN" ]] || { echo "Refusing overwrite: $RUN"; exit 2; }
[[ -d "$STAGE/robotwin_unified" ]] || { echo 'Our r1 local stage is unavailable'; exit 2; }
mkdir -p "$RUN/code"
tar -xf "$REPO/artifacts/launch_bundles/robotwin_realclean8_probe_20260908_r2/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1 IMAGEWAM_MEM_TRIM_EVERY=100 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_CACHE="$STAGE/hf_cache"
printf '%s\n' "$STAGE" > "$RUN/local_stage_path.txt"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 8'
"$PYTHON" scripts/data/stage_lerobot_v3_subset.py --dataset-source "$DATA" --stage-root "$STAGE" \
  --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 8 \
  2>&1 | tee "$RUN/staging.log"
"$PYTHON" scripts/analysis/probe_robotwin_realclean8_20260908.py prepare --stage "$STAGE" --output "$RUN/imagewam"
timeout --signal=TERM --kill-after=45s 20m "$PYTHON" -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29620 \
  scripts/flux2/precompute_flux2_qwen3_embeds.py --config-path "$RUN/imagewam" --config-name config \
  2>&1 | tee "$RUN/qwen128.log"
timeout --signal=TERM --kill-after=45s 30m "$PYTHON" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 8 --num_machines 1 \
  --mixed_precision bf16 --main_process_port 29619 scripts/analysis/probe_robotwin_realclean8_20260908.py \
  train --config "$RUN/gae_wam/config.yaml" 2>&1 | tee "$RUN/gae_wam/launcher.log"
echo '[realclean-probe] finished; no formal training or checkpoint. Local stage preserved for inspection.'
