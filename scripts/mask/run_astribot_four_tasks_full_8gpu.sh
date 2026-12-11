#!/usr/bin/env bash

set -euo pipefail
umask 022
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="$(cd -- "$ROOT/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PYTHON="${TEACHER_PYTHON:-$BASE/.target3d_venv/bin/python}"
SAM_PYTHON="${SAM_PYTHON:-$BASE/envs/sam3/bin/python}"
PLAN="$ROOT/artifacts/astribot_four_tasks_full_v1/plan.json"
OUTPUT="$BASE/data/astribot_four_tasks_full_v1"
MODE="${1:-check}"

case "$MODE" in
  plan)
    exec "$PYTHON" scripts/data/prepare_astribot_four_task_assets.py --plan "$PLAN"
    ;;
  stage)

    exec "$PYTHON" scripts/data/prepare_astribot_four_task_assets.py --plan "$PLAN" --stage
    ;;
  check|run) ;;
  *) echo 'Usage: bash scripts/mask/run_astribot_four_tasks_full_8gpu.sh {plan|stage|check|run}' >&2; exit 2;;
esac

"$PYTHON" - "$PLAN" "$MODE" <<'PY'
import json, pathlib, sys
p = json.loads(pathlib.Path(sys.argv[1]).read_text())
ready = True
for name, spec in p['profiles'].items():
    marker = pathlib.Path(p['stage_dir']) / (name + '_ready.json')
    ok = marker.exists() and all((pathlib.Path(r) / 'meta/info.json').exists() for r in spec['staged_roots'])
    if ok:
        d = json.loads(marker.read_text())
        ok = d['episodes'] == spec['num_episodes'] and d['frames'] == spec['num_frames']
    ready &= ok
    print(name, 'episodes=', spec['num_episodes'], 'windows=', spec['windows'], 'staged=', ok)
print('3D training admission: HOLD (candidate diagnostics only). No policy training in this script.')
if sys.argv[2] == 'run' and not ready:
    raise SystemExit('Stage data first on the source-mounted host. No GPU work was started.')
PY
if [[ "$MODE" == check ]]; then exit 0; fi

mkdir -p "$OUTPUT"
exec 9>"$OUTPUT/preprocessing.lock"
flock -n 9 || { echo 'Another four-task preprocessing invocation owns this output; exiting.' >&2; exit 2; }
IFS=',' read -r -a DEVICES <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC="${#DEVICES[@]}"
[[ "$NPROC" -eq 8 ]] || { echo 'Expected an allocated eight-GPU job.' >&2; exit 2; }
"$PYTHON" - <<'PY'
import torch, mujoco, pyarrow, av
assert torch.cuda.device_count() == 8, 'Expected 8 visible CUDA devices'
PY
[[ -x "$SAM_PYTHON" && -f "$BASE/checkpoints/sam3_modelscope/sam3.pt" ]] || exit 2
MODEL="/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml"
[[ -f "$MODEL" ]] || { echo "Missing FK-only diagnostic model: $MODEL" >&2; exit 2; }
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOGS="$OUTPUT/logs/$STAMP"
mkdir -p "$LOGS"

wait_own_workers() {
  local status=0 pid
  for pid in "${PIDS[@]}"; do wait "$pid" || status=1; done
  return "$status"
}

for PROFILE in basketball fold_towel penholder pack_gift; do
  ROLES=(target)
  [[ "$PROFILE" != pack_gift ]] || ROLES=(target container)
  HEIGHT=144; WIDTH=256
  if [[ "$PROFILE" == penholder ]]; then HEIGHT=288; WIDTH=512; fi
  SOURCE_ROOT="$("$PYTHON" - "$PLAN" "$PROFILE" <<'PY'
import json,pathlib,sys
p=json.load(open(sys.argv[1]))
print(pathlib.Path(p['stage_dir']) / sys.argv[2])
PY
)"
  for ROLE in "${ROLES[@]}"; do
    STORE="$OUTPUT/masks/${PROFILE}_${ROLE}"
    TEACHERS="$OUTPUT/teachers/${PROFILE}_${ROLE}"
    ARGS=(--profile "$PROFILE" --target-role "$ROLE" --source-root "$SOURCE_ROOT"
      --output-dir "$STORE" --height "$HEIGHT" --width "$WIDTH"
      --sam3-repo "$BASE/third_party/sam3" --checkpoint "$BASE/checkpoints/sam3_modelscope/sam3.pt"
      --checkpoint-source modelscope:facebook/sam3)
    "$SAM_PYTHON" scripts/mask/generate_astribot_cached_masks.py "${ARGS[@]}" --initialize-only
    "$PYTHON" scripts/mask/reuse_astribot_four_task_masks.py --plan "$PLAN" --profile "$PROFILE" \
      --role "$ROLE" --destination "$STORE" >> "$LOGS/${PROFILE}_${ROLE}_reuse.log" 2>&1
    PIDS=()
    for ((SHARD=0; SHARD<NPROC; SHARD++)); do
      CUDA_VISIBLE_DEVICES="${DEVICES[$SHARD]}" "$SAM_PYTHON" scripts/mask/generate_astribot_cached_masks.py \
        "${ARGS[@]}" --num-shards "$NPROC" --shard-index "$SHARD" \
        > "$LOGS/${PROFILE}_${ROLE}_mask_$SHARD.log" 2>&1 &
      PIDS+=("$!")
    done
    wait_own_workers
    "$PYTHON" scripts/mask/audit_astribot_mask_store.py --mask-store "$STORE" --require-complete \
      --output-json "$LOGS/${PROFILE}_${ROLE}_mask_audit.json"
    "$PYTHON" scripts/mask/render_astribot_mask_store.py --mask-store "$STORE" \
      --selected-position 0 --output "$LOGS/${PROFILE}_${ROLE}_preview.jpg"
    TARGS=(--mask-store "$STORE" --output "$TEACHERS" --offset 16 --candidate-3d --model "$MODEL")
    "$PYTHON" scripts/geometry/export_astribot_full_teachers.py "${TARGS[@]}" --initialize-only
    PIDS=()
    for ((SHARD=0; SHARD<NPROC; SHARD++)); do
      CUDA_VISIBLE_DEVICES="${DEVICES[$SHARD]}" "$PYTHON" scripts/geometry/export_astribot_full_teachers.py \
        "${TARGS[@]}" --device cuda --batch-size 8 --num-shards "$NPROC" --shard-index "$SHARD" \
        > "$LOGS/${PROFILE}_${ROLE}_teacher_$SHARD.log" 2>&1 &
      PIDS+=("$!")
    done
    wait_own_workers
    "$PYTHON" scripts/geometry/export_astribot_full_teachers.py "${TARGS[@]}" --audit-only \
      > "$LOGS/${PROFILE}_${ROLE}_teacher_audit.json"
  done
done
echo 'Full masks + dense 2D + candidate 3D exported. 3D training still HOLD. No policy started.'
