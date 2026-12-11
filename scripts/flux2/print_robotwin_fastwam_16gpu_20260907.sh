#!/usr/bin/env bash

set -euo pipefail
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARM="${1:-geoeffect}"
SPLIT="${2:-clean}"
case "$ARM" in imagewam|geoeffect) ;; *) echo 'Expected imagewam or geoeffect' >&2; exit 2 ;; esac
case "$SPLIT" in clean|all) ;; *) echo 'Expected clean or all' >&2; exit 2 ;; esac
CONFIG_DIR="$TASK_REPO/artifacts/reports/robotwin_fastwam_16gpu_20260907/final/$SPLIT"
[[ -s "$CONFIG_DIR/$ARM.yaml" ]] || { echo "Prepare configs first: $CONFIG_DIR/$ARM.yaml" >&2; exit 2; }
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
printf '%s\n' '# TEMPLATE ONLY: data, teacher provenance/quality, actual sample checks and 16-GPU smoke must pass first.'
printf '%s\n' 'set -euo pipefail'
printf '%s\n' '# One method uses all 16 GPUs. For 2 x 8, run once per node with different NODE_RANK.'
printf 'cd %q\n' "$TASK_REPO"
printf '%s\n' 'export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false'
printf 'export PYTHONPATH=%q\n' "$TASK_REPO:$TASK_REPO/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
printf '%s\n' ': "${NODE_RANK:?Set 0 on node 0, 1 on node 1}"' ': "${MASTER_ADDR:?Set the reachable node-0 address on BOTH nodes}"'
printf '%s\n' ': "${RUN_DIR:?Set the SAME fresh, writable shared run directory on both nodes}"'
printf '%s\n' '# Prepare RUN_DIR once on node 0; never point it at a historical run.'
printf '%s\n' 'if [[ "$NODE_RANK" == 0 ]]; then mkdir "$RUN_DIR"; fi'
printf '%s\n' '# Set a PRIVATE writable HF_DATASETS_CACHE on each node; preserve source data/cache directories.'
printf '%s\n' ': "${HF_DATASETS_CACHE:?Set a private writable cache path}"'
printf '%q ' "$PYTHON_BIN" -m accelerate.commands.launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 16 --num_machines 2
printf '%s ' '--machine_rank "$NODE_RANK" --main_process_ip "$MASTER_ADDR" --main_process_port "${MASTER_PORT:-29681}"'
printf '%q ' --deepspeed_multinode_launcher standard scripts/train.py --config-path "$CONFIG_DIR" --config-name "$ARM"
printf '%s\n' '"output_dir=$RUN_DIR" "hydra.run.dir=$RUN_DIR/hydra" resume=null'
printf '%s\n' '# No implicit resume. A true resume requires this run own complete optimizer/scheduler/RNG state.'
printf '%s\n' '# For 1 x 16, use --num_machines 1 --machine_rank 0 and a local rendezvous address.'
