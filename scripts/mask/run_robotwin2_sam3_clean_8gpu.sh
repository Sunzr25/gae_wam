#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
SAM_PYTHON="${SAM_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
SAM3_REPO="${SAM3_REPO:-/data/user/mask3dimagewam/third_party/sam3}"
SAM_CHECKPOINT="${SAM_CHECKPOINT:-/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt}"
ONE_EPISODE_PER_TASK="${ONE_EPISODE_PER_TASK:-true}"

if [ "${ONE_EPISODE_PER_TASK}" = "true" ]; then
  OUTPUT_DIR="${MASK_OUTPUT_DIR:-${PREP_ROOT}/robotwin_sam3_masks_pilot50_v1}"
  SUBSET_ARGS=(--one-episode-per-task)
elif [ "${ONE_EPISODE_PER_TASK}" = "false" ]; then
  OUTPUT_DIR="${MASK_OUTPUT_DIR:-${PREP_ROOT}/robotwin_sam3_masks_clean_v1}"
  SUBSET_ARGS=()
else
  echo "ONE_EPISODE_PER_TASK must be true or false." >&2
  exit 2
fi

for path in "${DATASET_ROOT}" "${SAM3_REPO}"; do
  [ -d "${path}" ] || { echo "Missing directory: ${path}" >&2; exit 2; }
done
for path in "${SAM_PYTHON}" "${SAM_CHECKPOINT}"; do
  [ -e "${path}" ] || { echo "Missing file: ${path}" >&2; exit 2; }
done
mkdir -p "${PREP_ROOT}" "${ARCHIVE_ROOT}"

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_COUNT="${GPU_COUNT:-$(nvidia-smi -L | awk 'END {print NR + 0}')}"
  GPU_IDS=()
  for ((index=0; index<GPU_COUNT; index++)); do GPU_IDS+=("${index}"); done
fi
NUM_SHARDS="${#GPU_IDS[@]}"
[ "${NUM_SHARDS}" -gt 0 ] || { echo "No visible GPUs." >&2; exit 2; }

COMMON=(
  --dataset-root "${DATASET_ROOT}"
  --archive-root "${ARCHIVE_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --sam3-repo "${SAM3_REPO}"
  --checkpoint "${SAM_CHECKPOINT}"
  --observation-offsets 0 16
  --download-missing
  "${SUBSET_ARGS[@]}"
)
INIT_ARGS=()
if [ "${OVERWRITE:-false}" = "true" ]; then INIT_ARGS+=(--overwrite); fi

echo "[robotwin-mask] output=${OUTPUT_DIR} shards=${NUM_SHARDS} pilot=${ONE_EPISODE_PER_TASK}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" "${SAM_PYTHON}" \
  scripts/mask/generate_robotwin2_sam3_masks.py \
  "${COMMON[@]}" "${INIT_ARGS[@]}" --initialize-only
mkdir -p "${OUTPUT_DIR}/logs"

pids=()
for ((shard=0; shard<NUM_SHARDS; shard++)); do
  gpu="${GPU_IDS[shard]}"
  log="${OUTPUT_DIR}/logs/shard-$(printf '%03d' "${shard}").log"
  echo "[robotwin-mask] shard=${shard} gpu=${gpu} log=${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
    "${SAM_PYTHON}" scripts/mask/generate_robotwin2_sam3_masks.py \
      "${COMMON[@]}" --num-shards "${NUM_SHARDS}" --shard-index "${shard}" \
      > >(tee -a "${log}") 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then status=1; fi
done
[ "${status}" -eq 0 ] || { echo "One or more mask shards failed." >&2; exit 1; }

PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" "${SAM_PYTHON}" \
  scripts/mask/audit_robotwin2_mask_store.py \
  --mask-store "${OUTPUT_DIR}" --require-complete \
  --output-json "${OUTPUT_DIR}/audit.json"
