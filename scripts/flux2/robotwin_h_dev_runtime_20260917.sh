#!/usr/bin/env bash

export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$CACHE/xdg" HF_HOME="$CACHE/huggingface" MPLCONFIGDIR="$CACHE/matplotlib"
export ROBOTWIN_H_DEV_CACHE="$CACHE"
mkdir -p "$XDG_CACHE_HOME/torch/kernels" "$MPLCONFIGDIR"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==8, "Assign exactly eight GPUs"'
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
RUNTIME="$REPO/artifacts/launch_bundles/robotwin_imagewam_full50_eval_20260910_r2_official/runtime/$DRIVER"
if [[ ! -r "$RUNTIME/nvidia_icd.json" ]]; then
  RUNTIME="$REPO/artifacts/runtime/robotwin-h-dev/$DRIVER"
fi
[[ -r "$RUNTIME/nvidia_icd.json" ]] || { echo "No prepared Vulkan runtime for driver $DRIVER; stopping before simulation" >&2; exit 2; }


"$PYTHON" "$REPO/scripts/setup/prepare_nvidia_vulkan_runtime.py" \
  --output-root "$(dirname "$RUNTIME")" --verify-only > "$CACHE/runtime_validation.json"
echo "[runtime] driver=$DRIVER matched_bundle=$RUNTIME validation=$CACHE/runtime_validation.json"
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
[[ -x "$FFMPEG" ]] || { echo 'ffmpeg not executable' >&2; exit 2; }
mkdir -p "$CACHE/bin"
ln -s "$FFMPEG" "$CACHE/bin/ffmpeg"
export PATH="$CACHE/bin:$PATH" IMAGEIO_FFMPEG_EXE="$FFMPEG"
