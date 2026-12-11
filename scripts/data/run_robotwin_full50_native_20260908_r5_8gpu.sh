#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
BASE=/data/user/mask3dimagewam
RUN="$BASE/runs/robotwin-full50-native-20260908-r5"
PREVIOUS="$BASE/runs/robotwin-full50-native-20260908-r3"
DATA=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
PYTHON="$BASE/.target3d_venv/bin/python"
[[ -f "$PREVIOUS/summary.json" ]] || { echo 'Predecessor has not finished'; exit 2; }
[[ ! -e "$RUN" ]] || { echo "Refusing existing run: $RUN"; exit 2; }
exec {LOCK_FD}>"$REPO/artifacts/robotwin_geoeffect/full50_sidecars_v1/.full50-sidecars.lock"
flock -n "$LOCK_FD" || { echo 'Another full50 teacher task is active'; exit 2; }
mkdir -p "$RUN/code" "$RUN/logs" "$RUN/runtime/bin"
tar --keep-old-files -xf "$REPO/artifacts/launch_bundles/robotwin_full50_native_20260908_r5/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$RUN/code:$RUN/code/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$RUN/runtime/cache" MPLCONFIGDIR="$RUN/runtime/matplotlib"
export TORCH_EXTENSIONS_DIR="$RUN/runtime/torch_extensions"
ln -s "$REPO/third_party/RoboTwin/assets" "$RUN/code/third_party/RoboTwin/assets"
ln -s "$PYTHON" "$RUN/runtime/bin/python"
FFMPEG="$($PYTHON -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
ln -s "$FFMPEG" "$RUN/runtime/bin/ffmpeg"
export PATH="$RUN/runtime/bin:$PATH" IMAGEIO_FFMPEG_EXE="$FFMPEG"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
VULKAN="$REPO/artifacts/runtime/nvidia-vulkan/$DRIVER"
if [[ -f "$VULKAN/manifest.json" ]]; then
  "$PYTHON" scripts/setup/prepare_nvidia_vulkan_runtime.py \
    --output-root "$REPO/artifacts/runtime/nvidia-vulkan" --verify-only > "$RUN/logs/vulkan.log" 2>&1
  export LD_LIBRARY_PATH="$VULKAN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export VK_ICD_FILENAMES="$VULKAN/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="$VULKAN/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="$VULKAN/lib/libvulkan.so.1"
fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv > "$RUN/devices.csv"
"$PYTHON" - <<'PY'
import shutil, subprocess, torch
assert torch.cuda.device_count() == 8
assert shutil.disk_usage('/data/user').free > 200*2**30
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not apps, f'Other GPU processes are active: {apps}; refusing to interfere'
PY
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/setup/audit_robotwin2_target3d_readiness.py \
  --require collection --robotwin-root "$RUN/code/third_party/RoboTwin" --robotwin-python "$PYTHON" \
  --output-json "$RUN/collection_preflight.json" > "$RUN/logs/collection_preflight.log" 2>&1
"$PYTHON" scripts/data/robotwin_full50_native_repair_20260908.py --run "$RUN" --repo "$RUN/code" \
  --data "$DATA" --prep "$PREP" --previous-run "$PREVIOUS" \
  --certificate "$REPO/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
