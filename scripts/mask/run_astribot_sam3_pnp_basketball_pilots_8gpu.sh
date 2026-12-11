#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ASTRIBOT_REPO_ROOT="${ASTRIBOT_REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
ASTRIBOT_SAM_ROOT="${ASTRIBOT_SAM_ROOT:-/data/user/mask3dimagewam}"
ASTRIBOT_MASK_OUTPUT_ROOT="${ASTRIBOT_MASK_OUTPUT_ROOT:-/data/user/mask3dimagewam/data/astribot_real_masks}"
ASTRIBOT_STAGING_ROOT="${ASTRIBOT_STAGING_ROOT:-/data/user/mask3dimagewam/data/astribot_real_pilot_sources_v1}"

cd "${ASTRIBOT_REPO_ROOT}"

gpu_count="$(nvidia-smi -L | awk 'END {print NR + 0}')"
if [ "${gpu_count}" -ne 8 ]; then
  echo "Expected the retained 8-GPU allocation, found ${gpu_count} GPUs." >&2
  exit 2
fi

required_paths=(
  "${ASTRIBOT_SAM_ROOT}/envs/sam3/bin/python"
  "${ASTRIBOT_SAM_ROOT}/third_party/sam3"
  "${ASTRIBOT_SAM_ROOT}/checkpoints/sam3_modelscope/sam3.pt"
  "${ASTRIBOT_STAGING_ROOT}/pnp"
  "${ASTRIBOT_STAGING_ROOT}/basketball"
)
for path in "${required_paths[@]}"; do
  [ -e "${path}" ] || { echo "Missing required path: ${path}" >&2; exit 2; }
done

echo "[astribot-mask-8gpu] preflight=pass host=$(hostname) gpus=${gpu_count} repo=${ASTRIBOT_REPO_ROOT} output=${ASTRIBOT_MASK_OUTPUT_ROOT} staging=${ASTRIBOT_STAGING_ROOT}"

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
REPO_ROOT="${ASTRIBOT_REPO_ROOT}" \
PROFILE=pnp \
MODE=pilot_root \
SOURCE_ROOT="${ASTRIBOT_STAGING_ROOT}/pnp" \
MASK_OUTPUT_DIR="${ASTRIBOT_MASK_OUTPUT_ROOT}/pnp_pilot_root_v5" \
SAM_PYTHON="${ASTRIBOT_SAM_ROOT}/envs/sam3/bin/python" \
SAM3_REPO="${ASTRIBOT_SAM_ROOT}/third_party/sam3" \
SAM_CHECKPOINT="${ASTRIBOT_SAM_ROOT}/checkpoints/sam3_modelscope/sam3.pt" \
OUTPUT_ROOT="${ASTRIBOT_MASK_OUTPUT_ROOT}" \
  bash scripts/mask/run_astribot_sam3_collection.sh

CUDA_VISIBLE_DEVICES=0,1 \
REPO_ROOT="${ASTRIBOT_REPO_ROOT}" \
PROFILE=basketball \
MODE=pilot_root \
SOURCE_ROOT="${ASTRIBOT_STAGING_ROOT}/basketball" \
MASK_OUTPUT_DIR="${ASTRIBOT_MASK_OUTPUT_ROOT}/basketball_pilot_root_v5" \
SAM_PYTHON="${ASTRIBOT_SAM_ROOT}/envs/sam3/bin/python" \
SAM3_REPO="${ASTRIBOT_SAM_ROOT}/third_party/sam3" \
SAM_CHECKPOINT="${ASTRIBOT_SAM_ROOT}/checkpoints/sam3_modelscope/sam3.pt" \
OUTPUT_ROOT="${ASTRIBOT_MASK_OUTPUT_ROOT}" \
  bash scripts/mask/run_astribot_sam3_collection.sh

echo "[astribot-mask-8gpu] completed=pnp,basketball"
