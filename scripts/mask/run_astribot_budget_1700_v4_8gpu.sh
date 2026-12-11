#!/usr/bin/env bash

set -euo pipefail
umask 022
BASE=/data/user/mask3dimagewam
ROOT="$BASE/maskimagewam"
cd "$ROOT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PYTHON="$BASE/envs/sam3/bin/python"
SELECTION="$ROOT/artifacts/astribot_real_masks/selection_budget_1700_v4"
RESULTS="$BASE/data/astribot_real_masks/selected_budget_1700_v4"
REPORT="$ROOT/artifacts/reports/astribot_mask_budget_v4_20260907"
[ "$(nvidia-smi -L | awk 'END {print NR+0}')" -eq 8 ] || exit 2
"$PYTHON" - "$REPORT/cache_admission.json" <<'PY'
import json,sys
v=json.load(open(sys.argv[1]))
assert v['cache_only_admitted'] is True
assert v['semantic_changes'] == []
PY
mkdir -p "$RESULTS"
CODE_ROOT="$RESULTS/code_r2"
if [ ! -d "$CODE_ROOT" ]; then
  mkdir "$CODE_ROOT"
  tar -xf "$REPORT/source_r2.tar" -C "$CODE_ROOT"
fi
cd "$CODE_ROOT"
export PYTHONPATH="$CODE_ROOT:$CODE_ROOT/src"
run_store() {
  local profile="$1" split="$2" role="$3" height=144 width=256
  case "$profile" in test_tubes|pen_cap|penholder) height=288; width=512;; esac
  local output="$RESULTS/${profile}_${split}_${role}_v7"
  local args=(--profile "$profile" --target-role "$role"
    --source-root "$BASE/data/astribot_real_selected_sources_v3/$profile"
    --selection-manifest "$SELECTION/${profile}_${split}.jsonl"
    --output-dir "$output" --sam3-repo "$BASE/third_party/sam3"
    --checkpoint "$BASE/checkpoints/sam3_modelscope/sam3.pt"
    --checkpoint-source modelscope:facebook/sam3 --height "$height" --width "$width")
  echo "[budget-mask] start $profile $split $role"
  "$PYTHON" scripts/mask/generate_astribot_cached_masks.py "${args[@]}" --initialize-only
  mkdir -p "$output/logs"
  local pids=() status=0 gpu
  for gpu in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/mask/generate_astribot_cached_masks.py \
      "${args[@]}" --num-shards 8 --shard-index "$gpu" >> "$output/logs/shard-$gpu.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  [ "$status" -eq 0 ] || return "$status"
  "$PYTHON" scripts/mask/audit_astribot_mask_store.py --mask-store "$output" \
    --require-complete --output-json "$output/audit.json"
  CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/analysis/audit_astribot_teachers.py \
    --mask-store "$output" --device cuda --output-json "$output/teacher_audit.json"
  "$PYTHON" scripts/mask/render_astribot_mask_store.py --mask-store "$output" \
    --selected-position 0 --cell-width 320 --output "$output/preview_first.jpg"
  echo "[budget-mask] complete $profile $split $role"
}
echo '[budget-mask] basketball train/validation and pnp train/validation reuse v6 completed stores.'
echo '[budget-mask] test_tubes validation reuses completed v6; train uses frozen 100-episode selection.'
run_store test_tubes train target
for profile in unpack_parcel pen_cap fold_towel penholder pack_gift; do
  case "$profile" in
    unpack_parcel) roles=(target contents);;
    pen_cap) roles=(pen_body);;
    pack_gift) roles=(target container);;
    *) roles=(target);;
  esac
  for role in "${roles[@]}"; do
    for split in validation train; do run_store "$profile" "$split" "$role"; done
  done
done
echo '[budget-mask] generation complete; knife and pen-cap targets remain quality-held. No policy training.'
