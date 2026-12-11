#!/usr/bin/env bash
set -euo pipefail
REPO=/data/user/mask3dimagewam/maskimagewam
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
RUN=/data/user/mask3dimagewam/runs/robotwin-paper8-resource-probe-20260908-r1
[[ ! -e "$RUN" ]] || { echo "Refusing to overwrite $RUN"; exit 2; }
mkdir -p "$RUN/code"
tar -xf "$REPO/artifacts/launch_bundles/robotwin_paper8_resource_probe_20260908_r1/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 8'
overall=0
for method in imagewam geoeffect; do
  mkdir "$RUN/$method"
  echo "[resource-probe] $method: 32 synthetic optimizer steps, micro12 x accumulation4 x 8; no real dataset claim"
  status=0
  timeout --signal=TERM --kill-after=45s 25m "$PYTHON" -m accelerate.commands.launch \
    --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
    --num_processes 8 --num_machines 1 --mixed_precision bf16 --main_process_port 29618 \
    scripts/analysis/probe_robotwin_paper8_20260908.py \
    --method "$method" --steps 32 --output "$RUN/$method" \
    2>&1 | tee "$RUN/$method/launcher.log" || status=$?
  echo "[resource-probe] $method exit=$status"
  if [[ "$status" -ne 0 ]]; then overall=1; fi
done
echo "[resource-probe] bounded probe finished; no checkpoint or formal training was requested."
exit "$overall"
