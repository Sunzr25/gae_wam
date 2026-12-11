#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

PROFILE="${PROFILE:-pnp}"
MODE="${MODE:-pilot_root}"
SAM_PYTHON="${SAM_PYTHON:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
SAM3_REPO="${SAM3_REPO:-/data/user/mask3dimagewam/third_party/sam3}"
SAM_CHECKPOINT="${SAM_CHECKPOINT:-/data/user/mask3dimagewam/checkpoints/sam3_modelscope/sam3.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/mask3dimagewam/data/astribot_real_masks}"

case "${PROFILE}" in
  pnp)
    SOURCE_ROOT="${SOURCE_ROOT:-/data/datasets/s1_data/pnp_bak2/pnp_all/pnp_all}"
    ;;
  basketball)
    SOURCE_ROOT="${SOURCE_ROOT:-/data/mycroft/stable_vla_data/big_basketball}"
    ;;
  test_tubes)
    SOURCE_ROOT="${SOURCE_ROOT:-/data/mycroft/rldata/no08_transferring_test_tubes}"
    ;;
  unpack_parcel|pen_cap|fold_towel|penholder|pack_gift)
    : "${SOURCE_ROOT:?Set SOURCE_ROOT to the staged collection for the expanded profile}"
    ;;
  *)
    echo "Unknown Astribot profile: ${PROFILE}." >&2
    exit 2
    ;;
esac

case "${MODE}" in
  pilot_root)
    OUTPUT_DIR="${MASK_OUTPUT_DIR:-${OUTPUT_ROOT}/${PROFILE}_pilot_root_v5}"
    SUBSET_ARGS=(--one-episode-per-root)
    ;;
  selected)
    : "${SELECTION_MANIFEST:?Set SELECTION_MANIFEST to the train or validation JSONL}"
    selection_name="$(basename "${SELECTION_MANIFEST}" .jsonl)"
    OUTPUT_DIR="${MASK_OUTPUT_DIR:-${OUTPUT_ROOT}/${selection_name}_1700_v1_v5}"
    SUBSET_ARGS=(--selection-manifest "${SELECTION_MANIFEST}")
    ;;
  *)
    echo "MODE must be pilot_root or selected (got ${MODE}); full-source generation was retired for the 1700-episode plan." >&2
    exit 2
    ;;
esac

for path in "${SOURCE_ROOT}" "${SAM3_REPO}"; do
  [ -d "${path}" ] || { echo "Missing directory: ${path}" >&2; exit 2; }
done
for path in "${SAM_PYTHON}" "${SAM_CHECKPOINT}"; do
  [ -e "${path}" ] || { echo "Missing file: ${path}" >&2; exit 2; }
done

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
  --profile "${PROFILE}"
  --target-role "${TARGET_ROLE:-target}"
  --source-root "${SOURCE_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --sam3-repo "${SAM3_REPO}"
  --sam-version sam3
  --checkpoint "${SAM_CHECKPOINT}"
  --checkpoint-source modelscope:facebook/sam3
  --height "${MASK_HEIGHT:-144}"
  --width "${MASK_WIDTH:-256}"
  --observation-offsets 0 16
  "${SUBSET_ARGS[@]}"
)
INIT_ARGS=()
if [ "${OVERWRITE:-false}" = "true" ]; then INIT_ARGS+=(--overwrite); fi

mkdir -p "${OUTPUT_ROOT}"
echo "[astribot-mask] profile=${PROFILE} mode=${MODE} output=${OUTPUT_DIR} shards=${NUM_SHARDS}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" "${SAM_PYTHON}" \
  scripts/mask/generate_astribot_sam3_masks.py \
  "${COMMON[@]}" "${INIT_ARGS[@]}" --initialize-only
mkdir -p "${OUTPUT_DIR}/logs"

pids=()
for ((shard=0; shard<NUM_SHARDS; shard++)); do
  gpu="${GPU_IDS[shard]}"
  log="${OUTPUT_DIR}/logs/shard-$(printf '%03d' "${shard}").log"
  echo "[astribot-mask] shard=${shard} gpu=${gpu} log=${log}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
    "${SAM_PYTHON}" scripts/mask/generate_astribot_sam3_masks.py \
      "${COMMON[@]}" --num-shards "${NUM_SHARDS}" --shard-index "${shard}" \
      >> "${log}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then status=1; fi
done
[ "${status}" -eq 0 ] || { echo "One or more Astribot mask shards failed." >&2; exit 1; }

PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" "${SAM_PYTHON}" \
  scripts/mask/audit_astribot_mask_store.py \
  --mask-store "${OUTPUT_DIR}" --require-complete \
  --output-json "${OUTPUT_DIR}/audit.json"
