#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt}"
export SAM3_PYTHON="${SAM3_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
export V2_2_STORE="${V2_2_STORE:-${DATA_ROOT}/libero_sam3_masks_v2_2_final_8gpu/merged}"
export REPAIR_MANIFEST_DIR="${REPAIR_MANIFEST_DIR:-${REPO_ROOT}/artifacts/mask_v2_3_repair_manifest}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/libero_sam3_masks_v2_3_diagnostic_8gpu}"
export PROMPT_MAP="${PROMPT_MAP:-${REPO_ROOT}/configs/mask/libero_sam3_prompts_v2_3.json}"
export EPISODE_LIST="${EPISODE_LIST:-${REPAIR_MANIFEST_DIR}/diagnostic_episodes.jsonl}"
export NUM_GPUS="${NUM_GPUS:-8}"
export ALLOW_INCOMPLETE_MERGE=1
export REQUIRE_COMPLETE_AUDIT=0
export ALLOW_AUDIT_FAILURE=1

cd "${REPO_ROOT}"
"${SAM3_PYTHON}" scripts/mask/export_mask_repair_manifest.py \
  --audit "${V2_2_STORE}/audit.json" \
  --repair-tasks configs/mask/libero_sam3_v2_3_repair_tasks.list \
  --output-dir "${REPAIR_MANIFEST_DIR}"

exec bash scripts/mask/run_libero_sam3_8gpu.sh
