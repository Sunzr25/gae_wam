#!/usr/bin/env bash

set -euo pipefail
umask 022
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARM="${1:?Usage: launcher imagewam|geoeffect preflight|smoke|train}"
MODE="${2:-preflight}"
case "$ARM" in imagewam|geoeffect) ;; *) exit 2 ;; esac
case "$MODE" in preflight|smoke|train) ;; *) exit 2 ;; esac
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX_SRC=/data/user/gae_wam/ImageWAM/third_party/flux2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TASK_REPO:$TASK_REPO/src:$TASK_REPO/third_party/lerobot/src:$FLUX_SRC/src:$FLUX_SRC"
cd "$TASK_REPO"
if [[ "$MODE" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" scripts/analysis/prepare_robotwin_full50_pair_20260907.py \
    --output "artifacts/reports/robotwin_full50_pair_20260907/preflight-$ARM" --require-arm "$ARM"
  exit 0
fi

RUN_ROOT="/data/user/mask3dimagewam/runs/robotwin-full50-foundation-e5-seed42-20260907-r1/$ARM"
[[ "$MODE" != smoke ]] || RUN_ROOT="$RUN_ROOT-smoke"
BUNDLE="$TASK_REPO/artifacts/launch_bundles/robotwin_full50_pair_20260907_r1/source.tar"
[[ ! -e "$RUN_ROOT" ]] || { echo "Refusing overwrite/implicit resume: $RUN_ROOT" >&2; exit 2; }
[[ -s "$BUNDLE" ]] || { echo 'Frozen launch bundle missing' >&2; exit 2; }
"$PYTHON_BIN" - <<'PY'
import torch
assert torch.cuda.device_count()==8, 'Allocate exactly eight GPUs per arm; do not use the occupied basketball allocation.'
assert all(torch.cuda.get_device_properties(i).total_memory >= 70*2**30 for i in range(8)), 'Recipe targets H-class GPUs with >=80GB marketed memory.'
PY
mkdir -p "$RUN_ROOT/code" "$RUN_ROOT/logs"
tar --keep-old-files -xf "$BUNDLE" -C "$RUN_ROOT/code"
cd "$RUN_ROOT/code"
export PYTHONPATH="$RUN_ROOT/code:$RUN_ROOT/code/src:$RUN_ROOT/code/third_party/lerobot/src:$FLUX_SRC/src:$FLUX_SRC"
export WANDB_DISABLED=true IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True


"$PYTHON_BIN" scripts/analysis/prepare_robotwin_full50_pair_20260907.py \
  --output "$RUN_ROOT/readiness" --require-arm "$ARM" 2>&1 | tee "$RUN_ROOT/logs/preflight.log"
"$PYTHON_BIN" - <<'PY'
import json
s=json.load(open('artifacts/reports/robotwin_full50_pair_20260907/initialization.json'))
assert s['common_initialization_equal'], 'Shared model initialization audit did not pass.'
PY


STAGE_ROOT="$(mktemp -d "/tmp/robotwin-full50-${ARM}.XXXXXX")"
printf '%s\n' "$STAGE_ROOT" > "$RUN_ROOT/local_stage_path.txt"
DATA_ROOT=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
STAGE_ARGS=(--dataset-source "$DATA_ROOT" --stage-root "$STAGE_ROOT"
  --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 8
  --copy-tree "qwen_cache=$PREP/flux2_qwen3_cache_4b_len512_compact")
if [[ "$ARM" == geoeffect ]]; then
  STAGE_ARGS+=(--copy-tree "mask_sidecar=$PREP/robotwin_target_masks_geoeffect_full50_clean_v1"
    --copy-tree "geometry_sidecar=$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1")
fi
"$PYTHON_BIN" scripts/data/stage_lerobot_v3_subset.py "${STAGE_ARGS[@]}" \
  2>&1 | tee "$RUN_ROOT/logs/local_stage.log"
export HF_DATASETS_CACHE="$STAGE_ROOT/hf_cache"
OVERRIDES=("output_dir=$RUN_ROOT" "hydra.run.dir=$RUN_ROOT/hydra"
  "data.train.dataset_dirs=[$STAGE_ROOT/robotwin_unified]"
  "data.val.dataset_dirs=[$STAGE_ROOT/robotwin_unified]"
  "data.train.qwen_text_cache_dir=$STAGE_ROOT/qwen_cache"
  "data.val.qwen_text_cache_dir=$STAGE_ROOT/qwen_cache")
if [[ "$ARM" == geoeffect ]]; then
  OVERRIDES+=("data.train.processor.mask_sidecar_dir=$STAGE_ROOT/mask_sidecar"
    "data.val.processor.mask_sidecar_dir=$STAGE_ROOT/mask_sidecar"
    "data.train.processor.geometry_sidecar_dir=$STAGE_ROOT/geometry_sidecar"
    "data.val.processor.geometry_sidecar_dir=$STAGE_ROOT/geometry_sidecar")
fi
FINAL_STEP=7100
if [[ "$MODE" == smoke ]]; then
  OVERRIDES+=(stop_after_steps=64 save_every=64 save_training_state=false)
  FINAL_STEP=64
fi
PORT=29581
[[ "$ARM" != geoeffect ]] || PORT=29582
"$PYTHON_BIN" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port "$PORT" scripts/train.py \
  --config-path "$RUN_ROOT/readiness" --config-name "$ARM" "${OVERRIDES[@]}" \
  2>&1 | tee "$RUN_ROOT/logs/train.log"
printf -v FINAL_TAG 'step_%06d.pt' "$FINAL_STEP"
[[ -s "$RUN_ROOT/checkpoints/weights/$FINAL_TAG" ]] || { echo 'Expected final checkpoint missing' >&2; exit 2; }
echo "Completed $ARM $MODE: $RUN_ROOT/checkpoints/weights/$FINAL_TAG"

