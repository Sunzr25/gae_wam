#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-preflight}"
case "$MODE" in preflight|train) ;; *) echo 'Usage: launcher preflight|train [--accept-place-empty-cup-low-coverage]'; exit 2 ;; esac
if (( $# )); then shift; fi
QUALITY_ARGS=()
if (( $# )); then
  [[ $# == 1 && "$1" == --accept-place-empty-cup-low-coverage ]] || { echo 'Unknown argument'; exit 2; }
  QUALITY_ARGS+=("$1")
fi
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
export PYTHONPATH="$REPO:$REPO/src:$REPO/third_party/lerobot/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "$REPO"
if [[ "$MODE" == preflight ]]; then
  AUDIT="$(mktemp -d /tmp/robotwin-partial30k-preflight.XXXXXX)"
  CUDA_VISIBLE_DEVICES='' "$PYTHON" scripts/analysis/prepare_robotwin_partial_train_20260909.py \
    --stage /tmp/robotwin-partial30k-planned --run /tmp/not-launched --output "$AUDIT/prepared" "${QUALITY_ARGS[@]}"
  echo "CPU preflight report: $AUDIT/prepared/readiness.json"
  exit 0
fi
while IFS= read -r TASK_DEBUG_VAR; do unset "$TASK_DEBUG_VAR"; done < <(compgen -A variable IMAGEWAM_DEBUG_ || true)
OUTPUT_PARENT=/data/user/mask3dimagewam/runs/robotwin-partial-training-20260909
RUN="${RUN_DIR:-$OUTPUT_PARENT/geoeffect-30k-8gpu-seed42-r1}"
BUNDLE="$REPO/artifacts/launch_bundles/robotwin_partial_training_20260909_r1/source.tar"
[[ ! -e "$RUN" ]] || { echo "Refusing overwrite/implicit resume: $RUN"; exit 2; }
[[ -s "$BUNDLE" && -w "$(dirname "$RUN")" ]] || { echo 'Missing bundle or run parent is not writable'; exit 2; }
mkdir -p "$RUN/code" "$RUN/logs"
tar --keep-old-files -xf "$BUNDLE" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src:$RUN/code/third_party/lerobot/src:$FLUX/src:$FLUX"
STAGE="$(mktemp -d /tmp/robotwin-partial30k.XXXXXX)"
printf '%s\n' "$STAGE" > "$RUN/local_stage_path.txt"
export XDG_CACHE_HOME="$STAGE/xdg" MPLCONFIGDIR="$STAGE/matplotlib" TORCH_EXTENSIONS_DIR="$STAGE/torch_extensions"
CUDA_VISIBLE_DEVICES='' "$PYTHON" scripts/analysis/prepare_robotwin_partial_train_20260909.py \
  --stage "$STAGE" --run "$RUN" --output "$RUN/prepared" "${QUALITY_ARGS[@]}" 2>&1 | tee "$RUN/logs/preflight.log"
"$PYTHON" - <<'PY'
import os,shutil,subprocess,torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
assert torch.cuda.device_count() == 8, 'Requires all eight allocated GPUs'
assert all(torch.cuda.get_device_properties(i).total_memory >= 70*2**30 for i in range(8))
assert shutil.disk_usage('/data/user/mask3dimagewam/runs').free > 450*2**30, 'Six checkpoints need ~410 GiB plus headroom'
apps=[int(p) for p in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split() if int(p) != os.getpid()]
assert not apps, f'Other GPU processes active: {apps}'
PY
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
"$PYTHON" scripts/data/stage_lerobot_v3_subset.py \
  --dataset-source /data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified \
  --stage-root "$STAGE" --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 8 \
  --copy-tree "mask_sidecar=$PREP/robotwin_target_masks_geoeffect_full50_clean_partial_cup_retry_v1" \
  --copy-tree "geometry_sidecar=$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1" 2>&1 | tee "$RUN/logs/local_stage.log"
"$PYTHON" - "$RUN/prepared/config.yaml" "$STAGE" <<'PY'
import sys
from omegaconf import OmegaConf
c=OmegaConf.load(sys.argv[1])
for phase in ('train','val'):
    c.data[phase].processor.mask_sidecar_dir=sys.argv[2]+'/mask_sidecar'
    c.data[phase].processor.geometry_sidecar_dir=sys.argv[2]+'/geometry_sidecar'
OmegaConf.save(c,sys.argv[1])
PY
export HF_DATASETS_CACHE="$STAGE/hf_cache" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export IMAGEWAM_MEM_TRIM_EVERY=100 IMAGEWAM_MEM_TRIM_GC=1
"$PYTHON" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29620 \
  scripts/flux2/precompute_flux2_qwen3_embeds.py --config-path "$RUN/prepared" --config-name config 2>&1 | tee "$RUN/logs/qwen128.log"
"$PYTHON" -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --num_machines 1 --mixed_precision bf16 --main_process_port 29619 \
  scripts/train.py --config-path "$RUN/prepared" --config-name config 2>&1 | tee "$RUN/logs/train.log"
[[ -s "$RUN/checkpoints/weights/step_030000.pt" && -s "$RUN/checkpoints/state/step_030000/trainer_state.json" ]]
echo "Completed GeoEffect: $RUN/checkpoints/weights/step_030000.pt"
