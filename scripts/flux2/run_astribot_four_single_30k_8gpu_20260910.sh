#!/usr/bin/env bash

set -euo pipefail
umask 022
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python
PROFILE="${1:-}"
METHOD="${2:-}"
MODE="${3:-preflight}"
case "${PROFILE}" in basketball|fold_towel|penholder|pack_gift) ;; *)
  echo 'Usage: bash launcher.sh basketball|fold_towel|penholder|pack_gift imagewam|geoeffect preflight|train|resume [full-state-directory]' >&2; exit 2 ;;
esac
case "${METHOD}" in imagewam|geoeffect) ;; *) echo 'Choose imagewam or geoeffect' >&2; exit 2 ;; esac
case "${MODE}" in preflight|train|resume) ;; *) echo 'Unknown mode' >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true
RUN_PARENT=/data/user/mask3dimagewam/runs/astribot-four-single-30k-20260910-r1
export ASTRIBOT_RUN_DIR="${RUN_PARENT}/${PROFILE}-${METHOD}-s30000-seed42-${ASTRIBOT_RUN_TAG:-r1}"
BUNDLE="${REPO_ROOT}/artifacts/launch_bundles/astribot_four_single_30k_20260910_r2_qwen_fix/source.tar"
if [[ "${MODE}" == resume ]]; then
  [[ -d "${ASTRIBOT_RUN_DIR}/code" && -d "${4:-}" ]] || { echo 'Resume requires this existing run and its full state directory' >&2; exit 2; }
  [[ ! -e "${ASTRIBOT_RUN_DIR}/completed_30000.json" ]] || { echo 'Already completed; final optimizer state was released' >&2; exit 2; }
  case "${4}" in "${ASTRIBOT_RUN_DIR}"/checkpoints/state/step_*) ;; *) echo 'Resume must use this exact run/task/method' >&2; exit 2 ;; esac
  REPO_ROOT="${ASTRIBOT_RUN_DIR}/code"
fi
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:/data/user/gae_wam/ImageWAM/third_party/flux2/src:/data/user/gae_wam/ImageWAM/third_party/flux2"
export ASTRIBOT_MAX_STEPS=30000 ASTRIBOT_EPOCHS
PLAN="${REPO_ROOT}/artifacts/astribot_four_task_imagewam_20260910_r1/selection.json"
ASTRIBOT_EPOCHS="$("${PYTHON_BIN}" - "${PLAN}" "${PROFILE}" <<'PY'
import json,sys
steps=json.load(open(sys.argv[1]))['profiles'][sys.argv[2]]['steps_per_epoch']
print((30000+steps-1)//steps)
PY
)"
TASK="astribot_${PROFILE}_${METHOD}_30k"
cd "${REPO_ROOT}"


if [[ "${METHOD}" == geoeffect ]]; then
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/data/prepare_astribot_candidate_effect_cache.py preflight --profile "${PROFILE}"
fi
if [[ "${MODE}" == preflight ]]; then
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/data/prepare_astribot_four_task_imagewam.py preflight --profile "${PROFILE}"
  [[ -r "${BUNDLE}" && -w "${RUN_PARENT}" ]] || { echo 'Frozen bundle must be readable and this new run parent writable by platform UID' >&2; exit 2; }
  export ASTRIBOT_PREPARED_ROOT=/tmp/astribot-30k-preflight-not-created
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/flux2/train_astribot_four_30k.py "task=${TASK}" --cfg job --resolve
  echo "PREPARED ONLY: ${PROFILE}/${METHOD}, 30000 optimizer steps, global batch 64; no training started"
  exit 0
fi
"${PYTHON_BIN}" -c 'import torch; assert torch.cuda.device_count()==8, "Submit one job to a dedicated eight-GPU allocation"'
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
ASTRIBOT_PREPARED_ROOT="$(mktemp -d "${CACHE_BASE%/}/astribot-30k-${PROFILE}-${METHOD}-XXXXXXXX")"
export XDG_CACHE_HOME="${ASTRIBOT_PREPARED_ROOT}/.cache"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export MPLCONFIGDIR="${XDG_CACHE_HOME}/matplotlib"
LOG_FILE="${ASTRIBOT_RUN_DIR}/logs/${MODE}-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee "${LOG_FILE}") 2>&1
echo "[launch] task=${PROFILE} method=${METHOD} steps=30000 epoch_ceiling=${ASTRIBOT_EPOCHS} cache=${ASTRIBOT_PREPARED_ROOT}"
if [[ "${METHOD}" == geoeffect ]]; then
  CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" scripts/data/prepare_astribot_candidate_effect_cache.py prepare \
    --profile "${PROFILE}" --output "${ASTRIBOT_RUN_DIR}/assets/teacher_candidate_fk_v1"
fi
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


LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1 \
  "${PYTHON_BIN}" scripts/flux2/precompute_flux2_qwen3_embeds.py "task=${TASK}"


CUDA_VISIBLE_DEVICES='' "${PYTHON_BIN}" - "${ASTRIBOT_PREPARED_ROOT}" "${ASTRIBOT_RUN_DIR}/assets/qwen512" <<'QWEN_CACHE_CHECK'
import json,sys
from pathlib import Path
from types import SimpleNamespace
import torch
from gae_wam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT, RobotVideoDataset

prepared,cache=map(Path,sys.argv[1:])
if not cache.is_dir():
    raise FileNotFoundError(f'Missing Qwen cache directory: {cache}')
split_prompts={split: {DEFAULT_PROMPT.format(task=row['task'])
                      for row in json.loads((prepared/f'{split}.json').read_text())}
               for split in ('train','validation')}
if not all(split_prompts.values()):
    raise ValueError('Train and validation must both have task instructions')
reader=SimpleNamespace(qwen_text_cache_dir=str(cache), qwen_context_len=512,
                       qwen_text_cache_format='qwen3_flux2')
prompts=set.union(*split_prompts.values())
for prompt in sorted(prompts):
    print(f'[qwen/check] {prompt}', flush=True)
    hidden,mask=RobotVideoDataset._get_cached_qwen_context(reader,prompt)
    if not torch.isfinite(hidden).all() or not mask.any():
        raise ValueError(f'Nonfinite or empty Qwen context for {prompt!r}')
print('[qwen/check] PASS '+json.dumps(dict(unique_prompts=len(prompts),
    per_split={split:len(items) for split,items in split_prompts.items()},
    context_len=512)), flush=True)
QWEN_CACHE_CHECK
OVERRIDES=()
if [[ "${MODE}" == resume ]]; then OVERRIDES+=("resume=${4}"); fi
exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
  --num_processes 8 --main_process_port "${MASTER_PORT:-29583}" \
  scripts/flux2/train_astribot_four_30k.py "task=${TASK}" "${OVERRIDES[@]}"
