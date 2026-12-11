#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
PROFILE="${1:-}"
EPOCHS="${2:-10}"
MODE="${3:-preflight}"
case "${PROFILE}" in basketball|fold_towel|penholder|pack_gift) ;; *)
  echo 'Usage: bash launcher.sh basketball|fold_towel|penholder|pack_gift 10|30 preflight|train|resume [full-state-directory]' >&2; exit 2 ;;
esac
case "${EPOCHS}" in 10|30) ;; *) echo 'Choose a fixed 10- or 30-epoch budget' >&2; exit 2 ;; esac
case "${MODE}" in preflight|train|resume) ;; *) echo 'Unknown mode' >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export ASTRIBOT_EPOCHS="${EPOCHS}"
RUN_PARENT=/data/user/mask3dimagewam/runs/astribot-four-single-imagewam-20260910-r1
export ASTRIBOT_RUN_DIR="${RUN_PARENT}/${PROFILE}-e${EPOCHS}-seed42-${ASTRIBOT_RUN_TAG:-r1}"
BUNDLE="${REPO_ROOT}/artifacts/launch_bundles/astribot_four_single_imagewam_20260910_r1/source.tar"
if [[ "${MODE}" == resume ]]; then
  [[ -d "${ASTRIBOT_RUN_DIR}/code" && -d "${4:-}" ]] || { echo 'Resume requires the existing run and its full state directory' >&2; exit 2; }
  case "${4}" in "${ASTRIBOT_RUN_DIR}"/checkpoints/state/step_*) ;; *) echo 'Resume must use this exact run, task, and epoch budget' >&2; exit 2 ;; esac
  REPO_ROOT="${ASTRIBOT_RUN_DIR}/code"
fi
PLAN="${REPO_ROOT}/artifacts/astribot_four_task_imagewam_20260910_r1/selection.json"
export ASTRIBOT_MAX_STEPS
ASTRIBOT_MAX_STEPS="$("${PYTHON_BIN}" - "${PLAN}" "${PROFILE}" "${EPOCHS}" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))['profiles'][sys.argv[2]]
print(s['steps_per_epoch']*int(sys.argv[3]))
PY
)"
TASK="astribot_${PROFILE}_imagewam_full"
if [[ "${MODE}" == preflight ]]; then
  cd "${REPO_ROOT}"
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/data/prepare_astribot_four_task_imagewam.py preflight --profile "${PROFILE}"
  [[ -r "${BUNDLE}" && -w "${RUN_PARENT}" ]] || { echo 'Bundle must be readable and this task-owned run parent writable by the platform UID' >&2; exit 2; }
  export ASTRIBOT_PREPARED_ROOT=/tmp/astribot-imagewam-preflight-not-created
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/flux2/train_astribot_basketball.py "task=${TASK}" --cfg job --resolve
  echo "PREPARED ONLY: ${PROFILE}, ${EPOCHS} epochs, ${ASTRIBOT_MAX_STEPS} steps; no training started"
  exit 0
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.device_count()==8, "Submit to a dedicated existing eight-GPU allocation"'
if [[ "${MODE}" == train ]]; then
  [[ ! -e "${ASTRIBOT_RUN_DIR}" ]] || { echo "Refusing overwrite/implicit resume: ${ASTRIBOT_RUN_DIR}" >&2; exit 2; }
  [[ -r "${BUNDLE}" ]] || { echo 'Frozen source bundle missing' >&2; exit 2; }
  mkdir -p "${ASTRIBOT_RUN_DIR}/code" "${ASTRIBOT_RUN_DIR}/logs" "${ASTRIBOT_RUN_DIR}/assets"
  tar --keep-old-files -xf "${BUNDLE}" -C "${ASTRIBOT_RUN_DIR}/code"
fi
cd "${ASTRIBOT_RUN_DIR}/code"
export PYTHONPATH="${PWD}:${PWD}/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export IMAGEWAM_MEM_TRIM_EVERY=50 IMAGEWAM_MEM_TRIM_GC=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE_BASE="${ASTRIBOT_CACHE_BASE:-/tmp}"
export ASTRIBOT_PREPARED_ROOT
ASTRIBOT_PREPARED_ROOT="$(mktemp -d "${CACHE_BASE%/}/astribot-imagewam-${PROFILE}-XXXXXXXX")"
export XDG_CACHE_HOME="${ASTRIBOT_PREPARED_ROOT}/.cache"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
LOG_FILE="${ASTRIBOT_RUN_DIR}/logs/${MODE}-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee "${LOG_FILE}") 2>&1
echo "[launch] task=${PROFILE} epochs=${EPOCHS} steps=${ASTRIBOT_MAX_STEPS} cache=${ASTRIBOT_PREPARED_ROOT}"
"${PYTHON_BIN}" scripts/data/prepare_astribot_four_task_imagewam.py prepare \
  --profile "${PROFILE}" --output "${ASTRIBOT_PREPARED_ROOT}" --workers 4
"${PYTHON_BIN}" - "${ASTRIBOT_PREPARED_ROOT}" "${ASTRIBOT_RUN_DIR}/assets" <<'PY'
import json,shutil,sys
from pathlib import Path
cache,assets=map(Path,sys.argv[1:3])
for name in ('dataset_stats.json','train.json','validation.json','preparation_summary.json'):
    source,dest=cache/name,assets/name
    if dest.exists():
        if json.loads(source.read_text()) != json.loads(dest.read_text()):
            raise ValueError('Prepared data differs from the original run: '+name)
    else:
        shutil.copy2(source,dest)
PY
"${PYTHON_BIN}" scripts/flux2/precompute_flux2_qwen3_embeds.py "task=${TASK}"
OVERRIDES=()
if [[ "${MODE}" == resume ]]; then OVERRIDES+=("resume=${4}"); fi
exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port "${MASTER_PORT:-29583}" \
  scripts/flux2/train_astribot_basketball.py "task=${TASK}" "${OVERRIDES[@]}"
