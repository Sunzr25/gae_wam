#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/libero_sam3_masks_v2_1_repair_6gpu}"
export SAM3_PYTHON="${SAM3_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
export PROMPT_MAP="${PROMPT_MAP:-${REPO_ROOT}/configs/mask/libero_sam3_prompts_v2_1.json}"
export TASKS_FILE="${TASKS_FILE:-${REPO_ROOT}/configs/mask/libero_sam3_v2_1_repair_tasks.list}"
export NUM_GPUS="${NUM_GPUS:-6}"
export ONE_EPISODE_PER_TASK=1
export ALLOW_INCOMPLETE_MERGE=1
export REQUIRE_COMPLETE_AUDIT=0
export ALLOW_AUDIT_FAILURE=1

cd "${REPO_ROOT}"
exec bash scripts/mask/run_libero_sam3_8gpu.sh
