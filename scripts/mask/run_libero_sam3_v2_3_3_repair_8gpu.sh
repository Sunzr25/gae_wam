#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"


export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_GPUS="${NUM_GPUS:-8}"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt}"
export SAM3_PYTHON="${SAM3_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/libero_sam3_masks_v2_3_3_repair_8gpu}"
export PROMPT_MAP="${PROMPT_MAP:-${REPO_ROOT}/configs/mask/libero_sam3_prompts_v2_3_3.json}"
export TASKS_FILE="${TASKS_FILE:-${REPO_ROOT}/configs/mask/libero_sam3_v2_3_repair_tasks.list}"
export ACCEPTANCE_FILE="${ACCEPTANCE_FILE:-${REPO_ROOT}/artifacts/mask_v2_3_3_pudding_audit/acceptance.json}"

export ONE_EPISODE_PER_TASK=0
export ALLOW_INCOMPLETE_MERGE=1
export REQUIRE_COMPLETE_AUDIT=0
export ALLOW_AUDIT_FAILURE=1

cd "${REPO_ROOT}"


"${SAM3_PYTHON}" - "${ACCEPTANCE_FILE}" "${PROMPT_MAP}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

acceptance_path, prompt_path = map(Path, sys.argv[1:])
if not acceptance_path.is_file():
    raise SystemExit(f"Missing V2.3.3 acceptance gate: {acceptance_path}")

acceptance = json.loads(acceptance_path.read_text(encoding="utf-8"))
prompt_sha = hashlib.sha256(prompt_path.read_bytes()).hexdigest()

if acceptance.get("decision") != "accepted_pudding_regression":
    raise SystemExit(f"V2.3.3 pudding regression was not accepted: {acceptance_path}")
if acceptance.get("prompt_map_sha256") != prompt_sha:
    raise SystemExit(
        "Acceptance prompt SHA does not match the requested repair prompt: "
        f"{acceptance.get('prompt_map_sha256')} != {prompt_sha}"
    )

print(f"acceptance_gate=passed prompt_sha256={prompt_sha}")
PY

exec bash scripts/mask/run_libero_sam3_8gpu.sh
