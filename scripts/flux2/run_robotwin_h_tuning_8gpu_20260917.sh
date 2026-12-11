#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRIAL="${1:?Choose e0_reference|e1_balanced|e2_weakgeo|e3_weakagree|e4_lowlr|i1_matched}"
MODE="${2:-preflight}"
case "$TRIAL" in e0_reference|e1_balanced|e2_weakgeo|e3_weakagree|e4_lowlr|i1_matched) ;; *) exit 2 ;; esac
case "$MODE" in preflight|train|preflight30k|train30k) ;; *) echo 'Use preflight/train (6k), or preflight30k/train30k (fresh initialization)' >&2; exit 2 ;; esac
[[ $# -le 2 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
PARENT=/data/user/mask3dimagewam/runs/robotwin-h-tuning-clean-20260917
BUNDLE="$REPO/artifacts/launch_bundles/robotwin_partial_training_20260909_r1/source.tar"
[[ -r "$BUNDLE" && -d "$PARENT" && -w "$PARENT" && -x "$PARENT" ]] || {
  echo 'Frozen source or writable output parent unavailable' >&2; exit 2;
}
END_STEP=6000
if [[ "$MODE" == *30k ]]; then END_STEP=30000; fi
if [[ "$MODE" == preflight* ]]; then
  RUN="$(mktemp -d "$PARENT/${TRIAL}-${END_STEP}steps-preflight-XXXXXXXX")"
else
  RUN="$PARENT/${TRIAL}-seed42-${END_STEP}steps-r1"
  [[ ! -e "$RUN" ]] || { echo "Refusing overwrite/implicit resume: $RUN" >&2; exit 2; }
  mkdir "$RUN"
fi
mkdir "$RUN/code" "$RUN/logs"
tar --keep-old-files -xf "$BUNDLE" -C "$RUN/code"
CONFIG_DIR="$RUN/prepared"
LOG_DIR="$RUN/logs"
STAGE="$(mktemp -d /tmp/robotwin-h-tuning-XXXXXXXX)"
printf '%s\n' "$STAGE" > "$LOG_DIR/local_stage_path.txt"
export PYTHONPATH="$RUN/code:$RUN/code/src:$RUN/code/third_party/lerobot/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$STAGE/xdg" MPLCONFIGDIR="$STAGE/matplotlib"
export TORCH_EXTENSIONS_DIR="$STAGE/torch_extensions" HF_DATASETS_CACHE="$STAGE/hf_cache"
cd "$RUN/code"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/prepare_robotwin_h_tuning_20260917.py" \
  --trial "$TRIAL" --stage "$STAGE" --run "$RUN" --output "$CONFIG_DIR" --code-root "$RUN/code" --steps "$END_STEP" \
  2>&1 | tee "$LOG_DIR/preflight.log"
if [[ "$MODE" == preflight* ]]; then
  echo "[CPU preflight passed] $RUN/prepared/readiness.json; no GPU/model/simulator started"
  exit 0
fi

while IFS= read -r TASK_DEBUG_VAR; do unset "$TASK_DEBUG_VAR"; done < <(compgen -A variable IMAGEWAM_DEBUG_ || true)
"$PYTHON" - "$RUN" "$STAGE" "$CONFIG_DIR" "$LOG_DIR" <<'PY'
import json,shutil,sys,torch
from pathlib import Path
run,stage,config_dir,log_dir=map(Path,sys.argv[1:])
assert torch.cuda.device_count()==8, 'Assign exactly eight GPUs to this job'
assert all(torch.cuda.get_device_properties(i).total_memory >= 70*2**30 for i in range(8)), 'Requires >=80GB-class cards'
assert shutil.disk_usage(run).free > 20*2**30, 'Need final weights plus temporary save headroom'
r=json.loads((config_dir/'readiness.json').read_text())
assert shutil.disk_usage(stage).free > (r['data_stage_GiB']+20)*2**30, 'Insufficient local data/teacher/cache space'
(log_dir/'devices.json').write_text(json.dumps([dict(index=i,name=torch.cuda.get_device_name(i),
    total_bytes=torch.cuda.get_device_properties(i).total_memory) for i in range(8)],indent=2)+'\n')
PY
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
STAGE_ARGS=(--dataset-source /data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
  --stage-root "$STAGE" --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 4)
if [[ "$TRIAL" != i1_matched ]]; then
  STAGE_ARGS+=(--copy-tree "mask_sidecar=$PREP/robotwin_target_masks_geoeffect_full50_clean_partial_cup_retry_v1"
    --copy-tree "geometry_sidecar=$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1")
fi
"$PYTHON" scripts/data/stage_lerobot_v3_subset.py "${STAGE_ARGS[@]}" 2>&1 | tee "$LOG_DIR/local_stage.log"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export IMAGEWAM_MEM_TRIM_EVERY=100 IMAGEWAM_MEM_TRIM_GC=1
"$PYTHON" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29620 \
  scripts/flux2/precompute_flux2_qwen3_embeds.py --config-path "$CONFIG_DIR" --config-name config \
  2>&1 | tee "$LOG_DIR/qwen128.log"
"$PYTHON" -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --num_machines 1 --mixed_precision bf16 --main_process_port 29619 \
  scripts/train.py --config-path "$CONFIG_DIR" --config-name config 2>&1 | tee "$LOG_DIR/train.log"
"$PYTHON" - "$RUN" "$END_STEP" <<'PY'
from pathlib import Path
import json,sys
run=Path(sys.argv[1]); step=int(sys.argv[2]); expected=run/'checkpoints/weights'/f'step_{step:06d}.pt'
assert expected.is_file() and expected.stat().st_size > 0, 'Final checkpoint missing'
assert list((run/'checkpoints/weights').glob('*.pt')) == [expected], 'Unexpected intermediate checkpoint'
assert not list((run/'checkpoints/state').glob('step*')), 'Unexpected optimizer state'
(run/'completion.json').write_text(json.dumps(dict(trial=run.name,step=step,
    scheduler_horizon=step,initialized_from_base=True,final_weights=str(expected),
    intermediate_checkpoints=False,optimizer_state=False,evaluation_started=False),indent=2)+'\n')
PY
echo "[done] $TRIAL: independent $END_STEP-step run complete; no automatic eval or next training"
