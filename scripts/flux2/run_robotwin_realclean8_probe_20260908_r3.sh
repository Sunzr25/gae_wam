#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
RUN=/data/user/mask3dimagewam/runs/robotwin-realclean8-probe-20260908-r3
STAGE=/tmp/robotwin-realclean8-20260908.FeyNKF
[[ ! -e "$RUN" ]] || { echo "Refusing overwrite: $RUN"; exit 2; }
[[ -d "$STAGE/robotwin_unified" && -d "$STAGE/qwen128" ]] || { echo 'Our prepared local data/cache is unavailable'; exit 2; }
mkdir -p "$RUN/code"
tar -xf "$REPO/artifacts/launch_bundles/robotwin_realclean8_probe_20260908_r3/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src:$RUN/code/third_party/lerobot/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export IMAGEWAM_DEBUG_SKIP_FINAL_CHECKPOINT=1 IMAGEWAM_MEM_TRIM_EVERY=100 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_DATASETS_CACHE="$STAGE/hf_cache"
printf '%s\n' "$STAGE" > "$RUN/local_stage_path.txt"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
"$PYTHON" -c 'import torch; from lerobot.datasets.lerobot_dataset import LeRobotDataset; assert torch.cuda.device_count() == 8'
"$PYTHON" scripts/analysis/probe_robotwin_realclean8_20260908.py prepare --stage "$STAGE" --output "$RUN/imagewam"
"$PYTHON" - "$RUN/gae_wam/config.yaml" <<'PY'
import hashlib, sys
from omegaconf import OmegaConf
from scripts.flux2.precompute_flux2_qwen3_embeds import _collect_dataset_settings, _read_unique_prompts
from scripts.flux2.validate_qwen3_cache import _validate_payload
c = OmegaConf.load(sys.argv[1])
selections, caches, lengths, initial = _collect_dataset_settings(c.data)
prompts = _read_unique_prompts(selections, initial)
assert len(prompts) == 2416 and lengths == {128}
paths = [caches[0]/f'{hashlib.sha256(p.encode()).hexdigest()}.qwen3_flux2_len128.pt' for p in prompts]
assert all(p.is_file() for p in paths)
for path in paths[::302]:
    _validate_payload(path, 128, 7680)
print('LeRobot import and complete 2416-prompt Qwen128 coverage PASS; reusing this probe own cache')
PY
timeout --signal=TERM --kill-after=45s 30m "$PYTHON" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml --num_processes 8 --num_machines 1 \
  --mixed_precision bf16 --main_process_port 29619 scripts/analysis/probe_robotwin_realclean8_20260908.py \
  train --config "$RUN/gae_wam/config.yaml" 2>&1 | tee "$RUN/gae_wam/launcher.log"
echo '[realclean-probe] finished; no formal training or checkpoint. Local stage preserved for inspection.'
