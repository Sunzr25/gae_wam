#!/usr/bin/env bash


set -euo pipefail
umask 022
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROFILE="${1:-clean30k}"
MODE="${2:-preflight}"
case "$PROFILE" in clean30k|official) ;; *) echo 'Choose clean30k or official' >&2; exit 2 ;; esac
case "$MODE" in preflight|eval) ;; *) echo 'Choose preflight or eval' >&2; exit 2 ;; esac
PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX=/data/user/gae_wam/ImageWAM/third_party/flux2
RUN_PARENT=/data/user/mask3dimagewam/runs/robotwin-imagewam-full50-eval-20260910
WORK="$(mktemp -d "${RUN_PARENT}/${PROFILE}-${MODE}-XXXXXXXX")"
PACKET="$WORK/evaluation"
CACHE="$(mktemp -d /tmp/robotwin-imagewam-eval-cache-XXXXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$CACHE/xdg" HF_HOME="$CACHE/huggingface" MPLCONFIGDIR="$CACHE/matplotlib"
export TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions" TRITON_CACHE_DIR="$CACHE/triton"
export NUMBA_CACHE_DIR="$CACHE/numba" IMAGEWAM_WARP_CACHE_ROOT="$CACHE/warp"
export PYTHONPATH="$REPO:$REPO/src:$FLUX/src:$FLUX"
GPU_IDS="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
echo "[prepare] profile=$PROFILE mode=$MODE output=$PACKET"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$REPO/scripts/analysis/prepare_robotwin_imagewam_full50_eval_20260910.py" \
  --profile "$PROFILE" --output "$PACKET" --gpu-ids "$GPU_IDS"
if [[ "$MODE" == preflight ]]; then
  echo "[preflight] CPU configuration/checkpoint checks passed; no simulator or GPU job started. $PACKET"
  exit 0
fi

"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==8, "Assign exactly eight GPUs to this evaluation"'


DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
RUNTIME="$REPO/artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/runtime/$DRIVER"
[[ -r "$RUNTIME/nvidia_icd.json" ]] || { echo "No prepared Vulkan runtime for driver $DRIVER; no rollout started" >&2; exit 2; }
"$PYTHON" - "$RUNTIME" "$CACHE" <<'PY'
import json,sys
from pathlib import Path
runtime,cache=map(Path,sys.argv[1:])
for name,lib in [('nvidia_icd.json','libGLX_nvidia.so.0'),('10_nvidia.json','libEGL_nvidia.so.0')]:
    value=json.loads((runtime/name).read_text())
    value['ICD']['library_path']=str(runtime/'lib'/lib)
    (cache/name).write_text(json.dumps(value))
PY
export LD_LIBRARY_PATH="$RUNTIME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$CACHE/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$CACHE/10_nvidia.json"
export SAPIEN_VULKAN_LIBRARY_PATH="$RUNTIME/lib/libvulkan.so.1"
export PYOPENGL_PLATFORM=egl
unset MUJOCO_GL
FFMPEG="$(command -v ffmpeg || true)"
if [[ -z "$FFMPEG" ]]; then FFMPEG="$("$PYTHON" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"; fi
[[ -x "$FFMPEG" ]] || { echo 'ffmpeg is not executable' >&2; exit 2; }
mkdir -p "$CACHE/bin"
ln -s "$FFMPEG" "$CACHE/bin/ffmpeg"
export PATH="$CACHE/bin:$PATH" IMAGEIO_FFMPEG_EXE="$FFMPEG"
cd "$PACKET/code"
export PYTHONPATH="$PWD:$PWD/src:$FLUX/src:$FLUX"
for PHASE in clean random; do
  echo "[eval] $PHASE; full 50 tasks; official 100 episodes per task"
  "$PYTHON" - "$PACKET" "$PHASE" <<'PY'
import json,subprocess,sys
from pathlib import Path
packet,phase=Path(sys.argv[1]),sys.argv[2]
manifest=json.loads((packet/'manifest.json').read_text())
command=[sys.executable, 'experiments/robotwin/run_robotwin_manager.py', *manifest['command_overrides'][phase]]
with (packet/f'manager_{phase}.log').open('x') as log:
    subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
PY
  if [[ "$PHASE" == clean ]]; then
    "$PYTHON" scripts/analysis/summarize_robotwin_imagewam_full50_eval_20260910.py --packet "$PACKET" --phases clean
  fi
done
"$PYTHON" scripts/analysis/summarize_robotwin_imagewam_full50_eval_20260910.py --packet "$PACKET"
echo "[done] Clean 5000 + random 5000 complete: $PACKET/summary_clean_random"
