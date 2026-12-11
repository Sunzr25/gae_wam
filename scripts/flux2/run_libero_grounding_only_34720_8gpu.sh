#!/usr/bin/env bash

set -euo pipefail
umask 022

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_ROOT=/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-grounding-only-e10-lw0p02-seed42-r1
SNAPSHOT="${REPO_ROOT}/artifacts/launch_bundles/grounding_only_20260907_r1/source.tar"
[[ -s "${SNAPSHOT}" ]] || { echo "Missing frozen launch bundle: ${SNAPSHOT}" >&2; exit 2; }
[[ ! -e "${RUN_ROOT}" ]] || { echo "Refusing to overwrite/resume existing run: ${RUN_ROOT}" >&2; exit 2; }

"${PYTHON_BIN}" - <<'PY'
import torch
assert torch.cuda.device_count() == 8, 'This command requires the allocated eight-GPU worker.'
PY

mkdir "${RUN_ROOT}"
mkdir "${RUN_ROOT}/code" "${RUN_ROOT}/logs"
tar --keep-old-files -xf "${SNAPSHOT}" -C "${RUN_ROOT}/code"
cd "${RUN_ROOT}/code"
export PYTHONPATH="${RUN_ROOT}/code/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export IMAGEWAM_LEROBOT_VIDEO_BACKEND=pyav
export IMAGEWAM_MEM_TRIM_EVERY=50
export IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec > >(tee "${RUN_ROOT}/logs/train.log") 2>&1

"${PYTHON_BIN}" - <<'PY'
import json, math
from pathlib import Path
import yaml
c=yaml.safe_load(Path('configs/standalone/libero_geoeffect_grounding_only_e10_seed42.yaml').read_text())
info=[json.loads((Path(root)/'meta/info.json').read_text()) for root in c['data']['train']['dataset_dirs']]
assert sum(r['total_episodes'] for r in info)==1712
frames=sum(r['total_frames'] for r in info)
assert frames==277713
assert math.ceil(frames/(c['batch_size']*8)/c['gradient_accumulation_steps'])*c['num_epochs']==34720
assert c['resume'] is None and c['seed']==42 and c['model']['qwen_context_len']==512
g=c['model']['geometric_effect']
assert g['alignment']['agreement_weight']==0 and g['alignment']['edit_weight']==g['alignment']['action_weight']==1
assert g['teacher']['enable_3d'] and not c['model']['mask_enabled']
print('Grounding-only: seed42, 1712 demos, Qwen512, global batch80, 10 epochs / 34720 steps; no rollout evaluation.',flush=True)
PY

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port 29571 \
  scripts/train.py \
  --config-path "${RUN_ROOT}/code/configs/standalone" \
  --config-name libero_geoeffect_grounding_only_e10_seed42 \
  "hydra.run.dir=${RUN_ROOT}/hydra"

[[ -s "${RUN_ROOT}/checkpoints/weights/step_034720.pt" ]] || { echo 'Final step_034720 checkpoint missing.' >&2; exit 2; }
echo "Training complete: ${RUN_ROOT}/checkpoints/weights/step_034720.pt"
