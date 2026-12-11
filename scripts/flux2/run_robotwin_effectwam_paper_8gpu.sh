#!/usr/bin/env bash

set -euo pipefail
umask 022
MODE="${1:-preflight}"
case "$MODE" in preflight|run) ;; *) echo 'Usage: bash run_robotwin_effectwam_paper_8gpu.sh [preflight|run]' >&2; exit 2 ;; esac
[[ $# -le 1 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CODE="$REPO/artifacts/launch_bundles/robotwin_effectwam_paper_8gpu_20260914/code"
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
RUN="${RUN_DIR:-/data/user/mask3dimagewam/runs/robotwin-effectwam-paper30k-8gpu-20260914/r1}"
export PYTHONPATH="$CODE:$CODE/src:$CODE/third_party/lerobot/src:$FLUX/src:$FLUX"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
[[ -r "$CODE/scripts/analysis/prepare_robotwin_effectwam_paper_20260914.py" ]] || { echo 'Missing frozen source bundle' >&2; exit 2; }

CHECK="$(mktemp -d /tmp/robotwin-effectwam-paper-preflight.XXXXXXXX)"
echo "CPU preflight report: $CHECK/prepared/readiness.json"
cd "$CODE"
CUDA_VISIBLE_DEVICES='' "$PYTHON" scripts/analysis/prepare_robotwin_effectwam_paper_20260914.py \
  --run "$RUN" --output "$CHECK/prepared" --require-ready
[[ "$MODE" == run ]] || exit 0


[[ ! -e "$RUN" ]] || { echo "Refusing overwrite or implicit resume: $RUN" >&2; exit 2; }
[[ -w "$(dirname "$RUN")" ]] || { echo "Run parent is not writable: $(dirname "$RUN")" >&2; exit 2; }
while IFS= read -r TASK_DEBUG_VAR; do unset "$TASK_DEBUG_VAR"; done < <(compgen -A variable IMAGEWAM_DEBUG_ || true)
"$PYTHON" - <<'PY'
import torch
assert torch.cuda.device_count() == 8, 'This recipe requires eight allocated GPUs'
assert all(torch.cuda.get_device_properties(i).total_memory >= 70*2**30 for i in range(8)), 'Use 80GB-class GPUs or larger'
PY
mkdir "$RUN"
mkdir "$RUN/code" "$RUN/logs"
cp -R --preserve=mode,timestamps "$CODE/." "$RUN/code/"
cp -R --preserve=mode,timestamps "$CHECK/prepared" "$RUN/prepared"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src:$RUN/code/third_party/lerobot/src:$FLUX/src:$FLUX"
export HF_DATASETS_CACHE="$RUN/cache/hf_datasets" XDG_CACHE_HOME="$RUN/cache/xdg"
export MPLCONFIGDIR="$RUN/cache/matplotlib" TRITON_CACHE_DIR="$RUN/cache/triton"
export TORCH_EXTENSIONS_DIR="$RUN/cache/torch_extensions"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_DATASETS_CACHE" "$MPLCONFIGDIR" "$TORCH_EXTENSIONS_DIR"
"$PYTHON" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --num_machines 1 --mixed_precision bf16 \
  --main_process_port "${MASTER_PORT:-29641}" \
  scripts/train.py --config-path "$RUN/prepared" --config-name geoeffect \
  2>&1 | tee "$RUN/logs/train.log"
[[ -s "$RUN/checkpoints/weights/step_030000.pt" ]]
echo "Completed EffectWAM: $RUN/checkpoints/weights/step_030000.pt"
