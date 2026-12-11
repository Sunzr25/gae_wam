#!/usr/bin/env bash

set -euo pipefail
umask 022
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARM="${1:?Usage: launcher imagewam|geoeffect preflight|plan|smoke|train}"
MODE="${2:-preflight}"
case "$ARM" in imagewam|geoeffect) ;; *) exit 2 ;; esac
case "$MODE" in preflight|plan|smoke|train) ;; *) exit 2 ;; esac
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
FLUX_SRC=/data/user/gae_wam/ImageWAM/third_party/flux2
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$TASK_REPO:$TASK_REPO/src:$TASK_REPO/third_party/lerobot/src:$FLUX_SRC/src:$FLUX_SRC"
cd "$TASK_REPO"
if [[ "$MODE" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" scripts/analysis/prepare_robotwin_full50_pair_20260907.py \
    --world-size 16 --output "artifacts/reports/robotwin_full50_pair_16gpu_20260907/preflight-$ARM" --require-arm "$ARM"
  exit 0
fi

NNODES="${NNODES:-2}"
NODE_RANK="${NODE_RANK:?Set NODE_RANK=0 or 1 (once per node, NOT once per GPU)}"
[[ "$NNODES" == 1 || "$NNODES" == 2 ]] || { echo 'Supported layouts: 1 x 16 or 2 x 8 GPUs' >&2; exit 2; }
[[ "$NODE_RANK" =~ ^[01]$ ]] && (( NODE_RANK < NNODES )) || { echo 'Invalid NODE_RANK' >&2; exit 2; }
LOCAL_GPUS=$((16 / NNODES))
if [[ "$NNODES" == 2 ]]; then
  MASTER_ADDR="${MASTER_ADDR:?Set the SAME reachable node-0 IP on both nodes}"
  [[ "$MASTER_ADDR" != localhost && "$MASTER_ADDR" != 127.* && "$MASTER_ADDR" != ::1 ]] || { echo 'Two nodes require a reachable node-0 IP, not loopback' >&2; exit 2; }
else
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
DEFAULT_PORT=29581
[[ "$ARM" != geoeffect ]] || DEFAULT_PORT=29582
MASTER_PORT="${MASTER_PORT:-$DEFAULT_PORT}"
[[ "$MASTER_PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$MASTER_PORT >= 1024 && 10#$MASTER_PORT <= 65535 )) || { echo 'Invalid MASTER_PORT' >&2; exit 2; }
LAUNCH_ARGS=(--config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml
  --num_processes 16 --num_machines "$NNODES" --machine_rank "$NODE_RANK"
  --main_process_ip "$MASTER_ADDR" --main_process_port "$MASTER_PORT"
  --deepspeed_multinode_launcher standard)
if [[ "$MODE" == plan ]]; then

  printf '%q ' "$PYTHON_BIN" -m accelerate.commands.launch "${LAUNCH_ARGS[@]}"
  printf '\n'
  exit 0
fi

LAUNCH_ID="${LAUNCH_ID:?Set the SAME unique launch ID on all nodes; do not reuse an old attempt}"
[[ "$LAUNCH_ID" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'Use letters, digits, underscore or hyphen for LAUNCH_ID' >&2; exit 2; }
RUN_ROOT="/data/user/mask3dimagewam/runs/robotwin-full50-foundation-e5-seed42-16gpu-20260907-r1/$ARM"
[[ "$MODE" != smoke ]] || RUN_ROOT="$RUN_ROOT-smoke"
BUNDLE="$TASK_REPO/artifacts/launch_bundles/robotwin_full50_pair_16gpu_20260907_r1/source.tar"
[[ -s "$BUNDLE" ]] || { echo 'Frozen 16-GPU launch bundle missing' >&2; exit 2; }
SIGNATURE="$LAUNCH_ID:$ARM:$MODE:$NNODES:$MASTER_ADDR:$MASTER_PORT"

if [[ "$NODE_RANK" == 0 ]]; then
  mkdir -p "$(dirname "$RUN_ROOT")"
  mkdir "$RUN_ROOT" || { echo "Refusing overwrite/implicit resume: $RUN_ROOT" >&2; exit 2; }
  mkdir "$RUN_ROOT/code" "$RUN_ROOT/logs"

  trap 'printf "%s\n" "$SIGNATURE" > "$RUN_ROOT/launch_failed"' ERR
  tar --keep-old-files -xf "$BUNDLE" -C "$RUN_ROOT/code"
  cd "$RUN_ROOT/code"
  export PYTHONPATH="$PWD:$PWD/src:$PWD/third_party/lerobot/src:$FLUX_SRC/src:$FLUX_SRC"
  CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" scripts/analysis/prepare_robotwin_full50_pair_20260907.py \
    --world-size 16 --output "$RUN_ROOT/readiness" --require-arm "$ARM" \
    2>&1 | tee "$RUN_ROOT/logs/preflight.log"
  STAGE_ROOT="$(mktemp -d "/tmp/robotwin-full50-16gpu-${ARM}.XXXXXX")"


  printf '%s\n%s\n' "$SIGNATURE" "$STAGE_ROOT" > "$RUN_ROOT/launch_ready.tmp"
  mv "$RUN_ROOT/launch_ready.tmp" "$RUN_ROOT/launch_ready"
else
  DEADLINE=$((SECONDS + 600))
  until [[ -s "$RUN_ROOT/launch_ready" ]]; do
    [[ ! -s "$RUN_ROOT/launch_failed" ]] || { echo 'Node-0 preparation failed; inspect its preflight log' >&2; exit 2; }
    (( SECONDS < DEADLINE )) || { echo 'Timed out waiting for node-0 preparation' >&2; exit 2; }
    sleep 2
  done
  mapfile -t READY < "$RUN_ROOT/launch_ready"
  [[ "${READY[0]}" == "$SIGNATURE" ]] || { echo 'Launch ID/topology mismatch; refusing to join another attempt' >&2; exit 2; }
  STAGE_ROOT="${READY[1]}"
  mkdir "$STAGE_ROOT" || { echo 'Expected private node-local /tmp; stage already exists' >&2; exit 2; }
fi

cd "$RUN_ROOT/code"
export PYTHONPATH="$PWD:$PWD/src:$PWD/third_party/lerobot/src:$FLUX_SRC/src:$FLUX_SRC"
export WANDB_DISABLED=true IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NODE_LOG="$RUN_ROOT/logs/node$NODE_RANK"
mkdir "$NODE_LOG"
printf '%s\n' "$STAGE_ROOT" > "$NODE_LOG/local_stage_path.txt"
"$PYTHON_BIN" - "$LOCAL_GPUS" <<'PY'
import sys
import torch
n = int(sys.argv[1])
assert torch.cuda.device_count() == n, f'Allocate exactly {n} visible GPUs on this node; total world size is 16.'
assert all(torch.cuda.get_device_properties(i).total_memory >= 70*2**30 for i in range(n)), 'Targets H-class GPUs with >=80GB marketed memory.'
PY
DATA_ROOT=/data/user/gae_wam/ImageWAM/data/robotwin2.0/robotwin_unified
PREP=/data/user/gae_wam/ImageWAM/data/robotwin2.0/imagewam_prepared
STAGE_ARGS=(--dataset-source "$DATA_ROOT" --stage-root "$STAGE_ROOT"
  --task-indices "$(seq -s, 0 49)" --period 550 --keep-first 50 --workers 8
  --copy-tree "qwen_cache=$PREP/flux2_qwen3_cache_4b_len512_compact")
if [[ "$ARM" == geoeffect ]]; then
  STAGE_ARGS+=(--copy-tree "mask_sidecar=$PREP/robotwin_target_masks_geoeffect_full50_clean_v1"
    --copy-tree "geometry_sidecar=$PREP/robotwin_target_geometry_geoeffect_full50_clean_v1")
fi
"$PYTHON_BIN" scripts/data/stage_lerobot_v3_subset.py "${STAGE_ARGS[@]}" 2>&1 | tee "$NODE_LOG/local_stage.log"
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
"$PYTHON_BIN" -m accelerate.commands.launch "${LAUNCH_ARGS[@]}" scripts/train.py \
  --config-path "$RUN_ROOT/readiness" --config-name "$ARM" "${OVERRIDES[@]}" \
  2>&1 | tee "$NODE_LOG/train.log"
if [[ "$NODE_RANK" == 0 ]]; then
  printf -v FINAL_TAG 'step_%06d.pt' "$FINAL_STEP"
  [[ -s "$RUN_ROOT/checkpoints/weights/$FINAL_TAG" ]] || { echo 'Expected final checkpoint missing' >&2; exit 2; }
  echo "Completed $ARM $MODE with 16 GPUs: $RUN_ROOT/checkpoints/weights/$FINAL_TAG"
fi

