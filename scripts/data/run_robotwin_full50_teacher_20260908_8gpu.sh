#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
BASE=/data/user/mask3dimagewam
RUN="${RUN_DIR:-$BASE/runs/robotwin-full50-teacher-20260908-r1}"
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
DATA=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
SAM_PYTHON="$BASE/envs/sam3/bin/python"
PYTHON="$BASE/.target3d_venv/bin/python"
PILOT="$PREP/robotwin_target_masks_geoeffect_full50_pilot_v1"
MASK="$PREP/robotwin_target_masks_geoeffect_full50_clean_v1"
GEOMETRY="$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1"
AUDIT="$REPO/artifacts/robotwin_geoeffect/full50_sidecars_v1"
[[ ! -e "$RUN" ]] || { echo "Refusing to overwrite logs/code: $RUN" >&2; exit 2; }
mkdir -p "$AUDIT"
exec {LOCK_FD}>"$AUDIT/.full50-sidecars.lock"
flock -n "$LOCK_FD" || { echo 'Another full-50 teacher task owns the lock'; exit 2; }
[[ ! -e "$AUDIT/sidecar_audit.json" ]] || { echo 'Existing final audit: inspect before a new run'; exit 2; }
mkdir -p "$RUN/code" "$RUN/logs"
tar --keep-old-files -xf "$REPO/artifacts/launch_bundles/robotwin_full50_teacher_20260908/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HOME="$PREP/.cache/full50_teacher_20260908"
export HF_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet" HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=60 HF_HUB_ETAG_TIMEOUT=30
TASK_TMP="$(mktemp -d /tmp/robotwin-full50-teacher.XXXXXX)"
export TMPDIR="$TASK_TMP"
printf '%s\n' "$TASK_TMP" > "$RUN/local_temp_path.txt"
"$SAM_PYTHON" - <<'PY'
import shutil, torch, h5py, pyarrow
assert torch.cuda.device_count() == 8, 'Requires the retained eight-GPU allocation'
assert shutil.disk_usage('/data/user').free > 120*2**30, 'Insufficient space for missing raw ZIPs and new sidecars'
print('Teacher preflight: 8 GPUs; SAM/HDF5/Arrow imports OK', flush=True)
PY
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
[[ ${#GPU_IDS[@]} -eq 8 ]]
PROTOCOL="$RUN/code/configs/eval/robotwin_geoeffect_full50_clean_epoch5_v1.json"
COMMON=(--dataset-root "$DATA" --archive-root "$PREP/official_raw_clean"
  --sam3-repo "$BASE/third_party/sam3" --checkpoint "$BASE/checkpoints/sam3_modelscope/sam3.pt"
  --sam-version sam3 --observation-offsets 0 16 --download-missing)

run_shards() {
  local stage="$1" output="$2"
  shift 2
  local extra=("$@") pids=() status=0
  for shard in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$shard]}" "$SAM_PYTHON" scripts/mask/generate_robotwin2_sam3_masks.py \
      "${COMMON[@]}" --output-dir "$output" "${extra[@]}" --num-shards 8 --shard-index "$shard" \
      > "$RUN/logs/${stage}_shard_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  echo "[teacher] stage=$stage shard_pids=${pids[*]} output=$output"
  for pid in "${pids[@]}"; do
    if ! wait "$pid"; then status=1; fi
  done
  if [[ $status -ne 0 ]]; then
    echo "[teacher] $stage failed; partial processed episode-cameras retained. Logs: $RUN/logs" >&2
    for shard in 0 1 2 3 4 5 6 7; do tail -n 12 "$RUN/logs/${stage}_shard_${shard}.log" >&2; done
    return 1
  fi
}

echo '[teacher] Pilot 50 tasks x 1 clean episode x 3 cameras. Missing raw ZIPs download within each owning shard.'
"$SAM_PYTHON" scripts/mask/generate_robotwin2_sam3_masks.py "${COMMON[@]}" \
  --output-dir "$PILOT" --one-episode-per-task --initialize-only > "$RUN/logs/pilot_init.log" 2>&1
run_shards pilot "$PILOT" --one-episode-per-task
"$PYTHON" scripts/analysis/audit_robotwin_full50_mask_pilot.py --mask-root "$PILOT" \
  --output "$RUN/mask_pilot_audit.json" > "$RUN/logs/mask_pilot_audit.log" 2>&1

echo '[teacher] Export full-50 exact K/T (no depth/object pose); existing source ZIPs are read-only.'
if [[ ! -e "$GEOMETRY" ]]; then
  "$PYTHON" scripts/geometry/export_robotwin2_official_raw.py export --dataset-root "$DATA" \
    --archive-root "$PREP/official_raw_clean" --output-dir "$GEOMETRY" --variants clean \
    --observation-offsets 0 16 > "$RUN/logs/geometry_export.log" 2>&1
else
  "$PYTHON" - "$GEOMETRY/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m['status'] == 'complete' and m['selected_task_indices'] == list(range(50))
print('Reusing complete full-50 geometry, without overwriting it')
PY
fi
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py pilot-gate --pilot "$PILOT" \
  --geometry "$GEOMETRY" --protocol "$PROTOCOL" --output "$RUN/pilot_3d_quality.json" \
  > "$RUN/logs/pilot_3d_quality.log" 2>&1

echo '[teacher] Pilot passed; generate all 2,500 clean masks, reusing pilot episode-cameras.'
"$SAM_PYTHON" scripts/mask/generate_robotwin2_sam3_masks.py "${COMMON[@]}" \
  --output-dir "$MASK" --initialize-only > "$RUN/logs/full_init.log" 2>&1
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py reuse-pilot --pilot "$PILOT" --full "$MASK"
run_shards full "$MASK"
"$PYTHON" scripts/analysis/audit_robotwin_geoeffect_full50_sidecars.py --protocol "$PROTOCOL" \
  --mask-root "$MASK" --geometry-root "$GEOMETRY" --output "$AUDIT/sidecar_audit.json" \
  > "$RUN/logs/final_sidecar_audit.log" 2>&1
echo "[teacher] COMPLETE full-50 teacher audit: $AUDIT/sidecar_audit.json"
echo '[teacher] STOP: no policy training, checkpoint changes, or simulator evaluations.'
