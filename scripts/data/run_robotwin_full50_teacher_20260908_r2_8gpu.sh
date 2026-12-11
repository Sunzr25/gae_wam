#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO=/data/user/mask3dimagewam/maskimagewam
BASE=/data/user/mask3dimagewam
RUN="$BASE/runs/robotwin-full50-teacher-20260908-r2"
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
DATA=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
SAM_PYTHON="$BASE/envs/sam3/bin/python"
PYTHON="$BASE/.target3d_venv/bin/python"
PILOT="$PREP/robotwin_target_masks_geoeffect_full50_pilot_native_sam3_20260908"
MASK="$PREP/robotwin_target_masks_geoeffect_full50_clean_v1"
GEOMETRY="$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1"
NATIVE="$PREP/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2"
CERTIFICATE="$REPO/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
AUDIT="$REPO/artifacts/robotwin_geoeffect/full50_sidecars_v1"
DOWNLOAD="$REPO/artifacts/reports/robotwin_full50_teacher_20260908/download-r2/download_status.json"
[[ ! -e "$RUN" ]] || { echo "Refusing log/code overwrite: $RUN"; exit 2; }
mkdir -p "$AUDIT"
exec {LOCK_FD}>"$AUDIT/.full50-sidecars.lock"
flock -n "$LOCK_FD" || { echo 'Another full-50 teacher task is active'; exit 2; }
[[ ! -e "$AUDIT/sidecar_audit.json" ]]
mkdir -p "$RUN/code" "$RUN/logs"
tar --keep-old-files -xf "$REPO/artifacts/launch_bundles/robotwin_full50_teacher_20260908_r2/source.tar" -C "$RUN/code"
cd "$RUN/code"
export PYTHONPATH="$RUN/code:$RUN/code/src"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
STAGE="$(mktemp -d /tmp/robotwin-full50-teacher-r2.XXXXXX)"
export TMPDIR="$STAGE"
printf '%s\n' "$STAGE" > "$RUN/local_stage_path.txt"
"$SAM_PYTHON" - <<'PY'
import shutil, torch, av, h5py, pyarrow
assert torch.cuda.device_count() == 8
assert shutil.disk_usage('/data/user').free > 60*2**30
print('Offline teacher preflight PASS: eight GPUs, PyAV, HDF5, Arrow')
PY
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv | tee "$RUN/devices.csv"
"$PYTHON" scripts/data/stage_lerobot_v3_subset.py --dataset-source "$DATA" --stage-root "$STAGE" \
  --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 8 > "$RUN/logs/stage_data.log" 2>&1
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then IFS=',' read -r -a GPU_IDS <<< "$CUDA_VISIBLE_DEVICES";
else GPU_IDS=(0 1 2 3 4 5 6 7); fi
[[ ${#GPU_IDS[@]} -eq 8 ]]
PROTOCOL="$RUN/code/configs/eval/robotwin_full50_teacher_native_sam3_20260908.json"
COMMON=(--dataset-root "$STAGE/robotwin_unified" --variant clean
  --sam3-repo "$BASE/third_party/sam3" --checkpoint "$BASE/checkpoints/sam3_modelscope/sam3.pt"
  --sam-version sam3 --observation-offsets 0 16)
GENERATOR=scripts/mask/generate_robotwin2_sam3_masks_v3_video.py
run_shards() {
  local stage="$1" output="$2"; shift 2
  local extra=("$@") pids=() status=0
  for shard in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="${GPU_IDS[$shard]}" "$SAM_PYTHON" "$GENERATOR" "${COMMON[@]}" \
      --output-dir "$output" "${extra[@]}" --num-shards 8 --shard-index "$shard" \
      > "$RUN/logs/${stage}_shard_${shard}.log" 2>&1 &
    pids+=("$!")
  done
  echo "[teacher-r2] stage=$stage pids=${pids[*]}"
  for pid in "${pids[@]}"; do if ! wait "$pid"; then status=1; fi; done
  if [[ $status -ne 0 ]]; then
    for shard in 0 1 2 3 4 5 6 7; do tail -n 10 "$RUN/logs/${stage}_shard_${shard}.log" >&2; done
    return 1
  fi
}
echo '[teacher-r2] Pilot: preserve certified native15, annotate remaining35 using exact training videos.'
"$SAM_PYTHON" "$GENERATOR" "${COMMON[@]}" --output-dir "$PILOT" --one-episode-per-task \
  --initialize-only > "$RUN/logs/pilot_init.log" 2>&1
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py reuse-native --native "$NATIVE" \
  --target "$PILOT" --certificate "$CERTIFICATE"
run_shards pilot "$PILOT" --one-episode-per-task
# Always preserve failed 2D diagnostics; do not proceed to full masks on a failed pilot.
PILOT_2D_STATUS=0
"$PYTHON" scripts/analysis/audit_robotwin_full50_mask_pilot.py --mask-root "$PILOT" \
  --output "$RUN/mask_pilot_audit.json" > "$RUN/logs/mask_pilot_audit.log" 2>&1 || PILOT_2D_STATUS=$?
echo '[teacher-r2] Waiting for network-host ZIP receipt; geometry stays in this retained worker.'
"$PYTHON" - "$DOWNLOAD" <<'PY'
import json, sys, time
from pathlib import Path
p=Path(sys.argv[1])
while True:
    s=json.loads(p.read_text()) if p.is_file() else {}
    done=sum(r.get('status')=='verified' for r in s.get('files',{}).values())
    print(f'[teacher-r2] raw_verified={done}/50 status={s.get("status","pending")}',flush=True)
    if s.get('status')=='complete':
        assert done==50
        break
    if s.get('status')=='failed':
        raise SystemExit('Raw archive download failed; retaining pilot, no full masks or policy training.')
    time.sleep(60)
PY
if [[ ! -e "$GEOMETRY" ]]; then
  "$PYTHON" scripts/geometry/export_robotwin2_official_raw.py export --dataset-root "$DATA" \
    --archive-root "$PREP/official_raw_clean" --output-dir "$GEOMETRY" --variants clean \
    --observation-offsets 0 16 > "$RUN/logs/geometry_export.log" 2>&1
fi
PILOT_3D_STATUS=0
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py pilot-gate --pilot "$PILOT" \
  --geometry "$GEOMETRY" --protocol "$PROTOCOL" --output "$RUN/pilot_3d_quality.json" \
  > "$RUN/logs/pilot_3d_quality.log" 2>&1 || PILOT_3D_STATUS=$?
[[ $PILOT_2D_STATUS -eq 0 && $PILOT_3D_STATUS -eq 0 ]] || { echo 'Pilot quality needs correction; full collection blocked.'; exit 2; }
"$SAM_PYTHON" "$GENERATOR" "${COMMON[@]}" --output-dir "$MASK" --initialize-only > "$RUN/logs/full_init.log" 2>&1
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py reuse-native --native "$NATIVE" --target "$MASK" --certificate "$CERTIFICATE"
"$PYTHON" scripts/analysis/robotwin_full50_teacher_20260908.py reuse-pilot --pilot "$PILOT" --full "$MASK"
run_shards full "$MASK"
"$PYTHON" scripts/analysis/audit_robotwin_geoeffect_full50_sidecars.py --protocol "$PROTOCOL" \
  --mask-root "$MASK" --geometry-root "$GEOMETRY" --output "$AUDIT/sidecar_audit.json" \
  > "$RUN/logs/final_sidecar_audit.log" 2>&1
echo "[teacher-r2] COMPLETE audit=$AUDIT/sidecar_audit.json; no policy training or simulator evaluation."
