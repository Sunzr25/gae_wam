#!/usr/bin/env bash
set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
BASE=/data/user/mask3dimagewam
RUN="$BASE/runs/robotwin-empty-cup-retry-20260909-r1"
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
PYTHON="$BASE/.target3d_venv/bin/python"
[[ ! -e "$RUN" && ! -e "$PREP/robotwin_target_masks_geoeffect_full50_clean_partial_cup_retry_v1" ]] || { echo 'Refusing existing retry run/store'; exit 2; }
exec {LOCK_FD}>"$REPO/artifacts/robotwin_geoeffect/full50_sidecars_v1/.full50-sidecars.lock"
flock -n "$LOCK_FD" || { echo 'Another full50 teacher job is active'; exit 2; }
mkdir -p "$RUN/code" "$RUN/logs" "$RUN/runtime/bin"
tar --keep-old-files -xf "$REPO/artifacts/launch_bundles/robotwin_empty_cup_retry_20260909_r1/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$RUN/code:$RUN/code/src" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export XDG_CACHE_HOME="$RUN/runtime/cache" MPLCONFIGDIR="$RUN/runtime/matplotlib"
export TORCH_EXTENSIONS_DIR="$RUN/runtime/torch_extensions"
ln -s "$REPO/third_party/RoboTwin/assets" "$RUN/code/third_party/RoboTwin/assets"
ln -s "$PYTHON" "$RUN/runtime/bin/python"
FFMPEG="$($PYTHON -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
ln -s "$FFMPEG" "$RUN/runtime/bin/ffmpeg"
export PATH="$RUN/runtime/bin:$PATH" IMAGEIO_FFMPEG_EXE="$FFMPEG"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
VULKAN="$REPO/artifacts/runtime/nvidia-vulkan/$DRIVER"
[[ -f "$VULKAN/manifest.json" ]]
"$PYTHON" scripts/setup/prepare_nvidia_vulkan_runtime.py --output-root "$REPO/artifacts/runtime/nvidia-vulkan" --verify-only > "$RUN/logs/vulkan.log" 2>&1
export LD_LIBRARY_PATH="$VULKAN/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" VK_ICD_FILENAMES="$VULKAN/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$VULKAN/10_nvidia.json" SAPIEN_VULKAN_LIBRARY_PATH="$VULKAN/lib/libvulkan.so.1"
"$PYTHON" - <<'PY'
import shutil,subprocess,torch
assert torch.cuda.device_count() == 8
assert shutil.disk_usage('/data/user').free > 200*2**30
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
assert not apps, f'Other GPU processes active: {apps}'
PY
"$PYTHON" scripts/data/retry_robotwin_empty_cup_20260909.py --run "$RUN" --repo "$RUN/code" --prep "$PREP"
