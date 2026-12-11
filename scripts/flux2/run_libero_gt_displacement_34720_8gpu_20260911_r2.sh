#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO_ROOT=/data/user/mask3dimagewam/maskimagewam
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
RUN_ROOT=/data/user/gae_wam/ImageWAM/runs/libero-geoeffect-gt-displacement-e10-lw0p02-seed42-r2
BUNDLE_ROOT="${REPO_ROOT}/artifacts/launch_bundles/libero_gt_displacement_20260911_r2"
GT_ROOT="${REPO_ROOT}/artifacts/libero_gt_displacement_full_20260911_r3"
REPORT_ROOT="${REPO_ROOT}/artifacts/reports/libero_gt_displacement_training_20260911_r2"
[[ ! -e "${RUN_ROOT}" ]] || { echo "Refusing to overwrite or automatically resume ${RUN_ROOT}" >&2; exit 2; }
cd "${BUNDLE_ROOT}"
sha256sum --check source.sha256
"${PYTHON_BIN}" - "${GT_ROOT}" "${REPORT_ROOT}" <<'PY'
import json, sys, time
from pathlib import Path
root,report=map(Path,sys.argv[1:])
deadline=time.monotonic()+6*3600
print('Waiting for the already-running CPU extraction. No GPU model is loaded yet.',flush=True)
while time.monotonic()<deadline:
    path=root/'completion.json'
    if path.exists():
        try:
            status=json.loads(path.read_text())
        except json.JSONDecodeError:
            time.sleep(2)
            continue
        if status['status']!='READY':
            (report/'launch_status.json').write_text(json.dumps(dict(status='SKIPPED_EXTRACTION_FAILED',extraction=status,training_started=False),indent=2)+'\n')
            raise SystemExit('Mapping/extraction unavailable; skip the optional experiment. No training launched.')
        assert (status['tasks'],status['episodes'],status['frames'])==(40,1712,277713)
        assert not status['full_dataset_replay_validation']
        print('All 40 tasks / 1712 demos / 277713 frames exported. Starting the single approved GT control.',flush=True)
        break
    time.sleep(30)
else:
    raise SystemExit('CPU extraction did not finish within six hours; no training started, no auto-retry.')
PY

"${PYTHON_BIN}" - <<'PY'
import shutil, torch
assert torch.cuda.device_count()==8, 'Use the existing allocated eight-GPU worker.'
assert shutil.disk_usage('/data/user/gae_wam/ImageWAM/runs').free>220*1024**3, 'Need 220 GiB free for this new run; do not delete others automatically.'
PY
mkdir "${RUN_ROOT}"
mkdir "${RUN_ROOT}/code" "${RUN_ROOT}/logs"
tar --keep-old-files -xf "${BUNDLE_ROOT}/source.tar" -C "${RUN_ROOT}/code"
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
from gae_wam.models.backbones.gt_displacement_sidecar import GTDisplacementSidecar
c=yaml.safe_load(Path('configs/standalone/libero_geoeffect_gt_displacement_e10_seed42.yaml').read_text())
info=[json.loads((Path(root)/'meta/info.json').read_text()) for root in c['data']['train']['dataset_dirs']]
assert sum(x['total_episodes'] for x in info)==1712
assert sum(x['total_frames'] for x in info)==277713
assert math.ceil(277713/(c['batch_size']*8)/c['gradient_accumulation_steps'])*c['num_epochs']==34720
assert c['resume'] is None and c['seed']==42 and c['model']['qwen_context_len']==512
g=c['model']['geometric_effect']
assert g['alignment']['agreement_weight']==.5
assert g['alignment']['edit_weight']==g['alignment']['action_weight']==1
assert g['teacher']['enable_3d'] and not c['model']['mask_enabled']
store=GTDisplacementSidecar(g['gt_world_displacement_sidecar'])
source=json.loads((Path(g['gt_world_displacement_sidecar'])/'completion.json').read_text())
assert [str(Path(p).resolve()) for p in source['dataset_dirs']]==[str(Path(p).resolve()) for p in c['data']['train']['dataset_dirs']]
print('GT control: same base init/seed42/Qwen512/global batch80/34720 steps; both groundings + agreement retained.',flush=True)
print('Only label XYZ source changes. Save every1000; retain every5000 + latest weights, latest optimizer state.',flush=True)
PY
"${PYTHON_BIN}" - "${REPORT_ROOT}" "${RUN_ROOT}" <<'PY'
import datetime,json,sys
from pathlib import Path
(Path(sys.argv[1])/'launch_status.json').write_text(json.dumps(dict(status='TRAIN_LAUNCH_ENTERED',run=sys.argv[2],time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training_started=True),indent=2)+'\n')
PY
"${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port 29579 \
  scripts/train.py \
  --config-path "${RUN_ROOT}/code/configs/standalone" \
  --config-name libero_geoeffect_gt_displacement_e10_seed42 \
  "hydra.run.dir=${RUN_ROOT}/hydra"
[[ -s "${RUN_ROOT}/checkpoints/weights/step_034720.pt" ]] || { echo 'Final checkpoint missing.' >&2; exit 2; }
echo "GT control complete: ${RUN_ROOT}/checkpoints/weights/step_034720.pt"
