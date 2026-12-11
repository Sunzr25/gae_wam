#!/usr/bin/env bash

set -euo pipefail
umask 022
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
MODE="${1:-smoke}"
case "${MODE}" in smoke|train) ;; *) echo 'Usage: launcher smoke|train' >&2; exit 2 ;; esac
RUN_ROOT="/data/user/mask3dimagewam/runs/astribot-basketball-imagewam-e10-seed42-20260907-r1"
if [[ "${MODE}" == smoke ]]; then RUN_ROOT="${RUN_ROOT}-smoke"; fi
BUNDLE="${TASK_ROOT}/artifacts/launch_bundles/astribot_basketball_20260907_r1/source.tar"
[[ ! -e "${RUN_ROOT}" ]] || { echo "Refusing overwrite or implicit resume: ${RUN_ROOT}" >&2; exit 2; }
[[ -s "${BUNDLE}" ]] || { echo 'Frozen source bundle missing' >&2; exit 2; }
if [[ "${MODE}" == train ]]; then
  [[ -s "${TASK_ROOT}/artifacts/reports/astribot_basketball_pilot_20260907/smoke_admission.json" ]] || { echo 'Smoke approval report missing' >&2; exit 2; }
  "${PYTHON_BIN}" - "${TASK_ROOT}/artifacts/reports/astribot_basketball_pilot_20260907/smoke_admission.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s['passed'] and s['smoke_steps']==64 and s['formal_steps']==16620
PY
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.device_count()==8, "Requires existing eight-GPU allocation"'
mkdir -p "${RUN_ROOT}/code" "${RUN_ROOT}/logs"
tar --keep-old-files -xf "${BUNDLE}" -C "${RUN_ROOT}/code"
cd "${RUN_ROOT}/code"
export PYTHONPATH="${RUN_ROOT}/code/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec > >(tee "${RUN_ROOT}/logs/train.log") 2>&1
"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path
p=Path('/data/user/mask3dimagewam/data/astribot_basketball_imagewam_20260907_v1')
s=json.loads((p/'preparation_summary.json').read_text())
assert s['train']['episodes']==500 and s['validation']['episodes']==50 and s['planned_steps']==16620
assert not s['mask_used'] and not s['teacher_used']
print(json.dumps(s),flush=True)
PY
"${PYTHON_BIN}" scripts/flux2/precompute_flux2_qwen3_embeds.py task=astribot_basketball_imagewam_pilot
"${PYTHON_BIN}" scripts/analysis/audit_astribot_basketball_pilot.py \
 --prepared /data/user/mask3dimagewam/data/astribot_basketball_imagewam_20260907_v1 \
 --output "${RUN_ROOT}/data_audit"
OVERRIDES=()
if [[ "${MODE}" == smoke ]]; then
  OVERRIDES+=(stop_after_steps=64 save_every=64 eval_every=64 eval_num_samples=1 save_training_state=false)
fi
exec timeout --signal=TERM --kill-after=60s 129540s \
 "${PYTHON_BIN}" -m accelerate.commands.launch \
 --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
 --num_processes 8 --main_process_port 29573 \
 scripts/flux2/train_astribot_basketball.py task=astribot_basketball_imagewam_pilot \
 "output_dir=${RUN_ROOT}" "${OVERRIDES[@]}"
