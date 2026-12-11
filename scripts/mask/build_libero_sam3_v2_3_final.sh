#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export SAM3_PYTHON="${SAM3_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
export BASE_STORE="${BASE_STORE:-${DATA_ROOT}/libero_sam3_masks_v2_2_final_8gpu/merged}"
export REPAIR_STORE="${REPAIR_STORE:-${DATA_ROOT}/libero_sam3_masks_v2_3_3_repair_8gpu/merged}"
export OUTPUT_STORE="${OUTPUT_STORE:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"

cd "${REPO_ROOT}"
"${SAM3_PYTHON}" scripts/mask/audit_mask_store.py \
  --store "${REPAIR_STORE}" \
  --output "${REPAIR_STORE}/audit.json" \
  --min-valid-fraction 0.85
"${SAM3_PYTHON}" - "${REPAIR_STORE}/audit.json" <<'PY'
import json
import sys
from pathlib import Path

audit = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
failures = {
    "missing_prompt_stats_count": int(audit["missing_prompt_stats_count"]),
    "low_quality_prompt_count": int(audit["low_quality_prompt_count"]),
}
if any(failures.values()):
    raise SystemExit(f"Repair quality gate failed before overlay: {failures}")
print(f"repair_quality_gate=passed processed_episodes={audit['processed_episode_count']}")
PY

overlay_args=(
  --base-store "${BASE_STORE}"
  --repair-store "${REPAIR_STORE}"
  --base-prompt-map configs/mask/libero_sam3_prompts_v2_2.json
  --prompt-map configs/mask/libero_sam3_prompts_v2_3_3.json
  --repair-tasks configs/mask/libero_sam3_v2_3_repair_tasks.list
  --output-dir "${OUTPUT_STORE}"
)
if [ "${OVERWRITE:-0}" = "1" ]; then
  overlay_args+=(--overwrite)
fi
"${SAM3_PYTHON}" scripts/mask/overlay_mask_repair.py "${overlay_args[@]}"
"${SAM3_PYTHON}" scripts/mask/audit_mask_store.py \
  --store "${OUTPUT_STORE}" \
  --output "${OUTPUT_STORE}/audit.json" \
  --require-complete \
  --min-valid-fraction 0.85 \
  --min-endpoint-pair-valid-fraction 0.95
