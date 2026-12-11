#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

imagewam_require_env DATA_ROOT
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
imagewam_require_env MASK_SIDECAR_DIR

GPU_PER_NODE="${GPU_PER_NODE:-8}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
ACTION_INIT="${ACTION_INIT:-${REPO_ROOT}/checkpoints/action_dit_flux2_4b_libero_init.pt}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${REPO_ROOT}/checkpoints/imagewam_release/libero/flux2_klein_4b/model.pt}"
DATASET_STATS="${DATASET_STATS:-${REPO_ROOT}/checkpoints/imagewam_release/libero/flux2_klein_4b/dataset_stats.json}"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"

if [ ! -f "${BASE_CHECKPOINT}" ]; then
  echo "Missing ImageWAM base checkpoint: ${BASE_CHECKPOINT}" >&2
  exit 2
fi
if [ ! -f "${DATASET_STATS}" ]; then
  echo "Missing ImageWAM dataset statistics: ${DATASET_STATS}" >&2
  exit 2
fi
if [ ! -d "${MASK_SIDECAR_DIR}" ]; then
  echo "Missing mask sidecar directory: ${MASK_SIDECAR_DIR}" >&2
  exit 2
fi
MASK_STATUS="$(python - "${MASK_SIDECAR_DIR}/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit("missing")
with path.open("r", encoding="utf-8") as f:
    manifest = json.load(f)
if manifest.get("format") != "packed_frames_v1":
    raise SystemExit(f"bad-format:{manifest.get('format')}")
print(manifest.get("status", "missing-status"))
PY
)"
if [ "${MASK_STATUS}" != "complete" ]; then
  echo "Mask sidecar manifest must be packed_frames_v1 and complete; got ${MASK_STATUS}." >&2
  exit 2
fi

CACHE_COUNT="$(find "${QWEN_CACHE_DIR}" -maxdepth 1 -type f -name '*.qwen3_flux2_len512.pt' 2>/dev/null | wc -l)"
if [ "${CACHE_COUNT}" -ne 40 ]; then
  echo "Expected 40 Qwen len512 cache files in ${QWEN_CACHE_DIR}, got ${CACHE_COUNT}." >&2
  echo "Run scripts/flux2/precompute_libero_qwen3_cache.sh first." >&2
  exit 2
fi

imagewam_print_config GPU_PER_NODE DATA_ROOT MASK_SIDECAR_DIR QWEN_CACHE_DIR BASE_CHECKPOINT DATASET_STATS ACTION_INIT

TASK=libero_flux2_klein_4b_mask_imagewam \
ZERO_STAGE="${ZERO_STAGE:-1}" \
bash scripts/flux2/train_flux2_klein_imagewam.sh "${GPU_PER_NODE}" \
  "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
  "model.action_dit_pretrained_path=${ACTION_INIT}" \
  "data.train.dataset_dirs=${DATASET_DIRS}" \
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
  "data.train.qwen_context_len=512" \
  "data.train.pretrained_norm_stats=${DATASET_STATS}" \
  "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}" \
  "resume=${BASE_CHECKPOINT}" \
  "$@"
