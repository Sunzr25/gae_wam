#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

: "${DATA_ROOT:?Set DATA_ROOT to the LIBERO dataset root.}"
: "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to sam3.pt.}"
: "${OUTPUT_ROOT:?Set OUTPUT_ROOT for shard directories and the merged store.}"

NUM_GPUS="${NUM_GPUS:-8}"
SAM3_PYTHON="${SAM3_PYTHON:-${REPO_ROOT}/../envs/sam3/bin/python}"
SAM_VERSION="${SAM_VERSION:-sam3}"
CHECKPOINT_SOURCE="${CHECKPOINT_SOURCE:-modelscope:facebook/sam3@master}"
PROMPT_MAP="${PROMPT_MAP:-configs/mask/libero_sam3_prompts.json}"
TASKS_FILE="${TASKS_FILE:-}"
EPISODE_LIST="${EPISODE_LIST:-}"
ONE_EPISODE_PER_TASK="${ONE_EPISODE_PER_TASK:-0}"
ALLOW_INCOMPLETE_MERGE="${ALLOW_INCOMPLETE_MERGE:-0}"
REQUIRE_COMPLETE_AUDIT="${REQUIRE_COMPLETE_AUDIT:-1}"
ALLOW_AUDIT_FAILURE="${ALLOW_AUDIT_FAILURE:-0}"
AUDIT_MIN_VALID_FRACTION="${AUDIT_MIN_VALID_FRACTION:-0.85}"

if [ ! -x "${SAM3_PYTHON}" ]; then
  echo "Persistent SAM 3 Python not found: ${SAM3_PYTHON}" >&2
  echo "Run: SAM3_ENV=${REPO_ROOT}/../envs/sam3 bash scripts/mask/setup_sam3_env.sh" >&2
  exit 2
fi
if [ ! -d "${DATA_ROOT}" ]; then
  echo "LIBERO data root not found: ${DATA_ROOT}" >&2
  exit 2
fi
if [ ! -f "${SAM3_CHECKPOINT}" ]; then
  echo "SAM 3 checkpoint not found: ${SAM3_CHECKPOINT}" >&2
  exit 2
fi
if [ -n "${TASKS_FILE}" ] && [ ! -f "${TASKS_FILE}" ]; then
  echo "Task selection file not found: ${TASKS_FILE}" >&2
  exit 2
fi
if [ -n "${EPISODE_LIST}" ] && [ ! -f "${EPISODE_LIST}" ]; then
  echo "Episode selection file not found: ${EPISODE_LIST}" >&2
  exit 2
fi

selection_args=()
if [ "${ONE_EPISODE_PER_TASK}" = "1" ]; then
  selection_args+=(--one-episode-per-task)
fi
if [ -n "${TASKS_FILE}" ]; then
  while IFS= read -r task || [ -n "${task}" ]; do
    if [ -z "${task}" ] || [[ "${task}" == \#* ]]; then
      continue
    fi
    selection_args+=(--task "${task}")
  done < "${TASKS_FILE}"
fi
if [ -n "${EPISODE_LIST}" ]; then
  selection_args+=(--episode-list "${EPISODE_LIST}")
fi

"${SAM3_PYTHON}" - <<'PY'
import av
import huggingface_hub
import sam3
import torch

print(
    f"sam3_preflight=ok python={torch.__version__} "
    f"pyav={av.__version__} visible_gpus={torch.cuda.device_count()}"
)
PY

VISIBLE_GPU_COUNT="$("${SAM3_PYTHON}" -c 'import torch; print(torch.cuda.device_count())')"
if [ "${VISIBLE_GPU_COUNT}" -lt "${NUM_GPUS}" ]; then
  echo "Requested ${NUM_GPUS} GPUs, but PyTorch sees ${VISIBLE_GPU_COUNT}." >&2
  exit 2
fi

gpu_ids=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a gpu_ids <<<"${CUDA_VISIBLE_DEVICES}"
else
  for ((gpu_index = 0; gpu_index < NUM_GPUS; gpu_index++)); do
    gpu_ids+=("${gpu_index}")
  done
fi
if [ "${#gpu_ids[@]}" -lt "${NUM_GPUS}" ]; then
  echo "CUDA_VISIBLE_DEVICES exposes ${#gpu_ids[@]} entries, need ${NUM_GPUS}." >&2
  exit 2
fi

if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "preflight_only=complete"
  exit 0
fi

mkdir -p "${OUTPUT_ROOT}/logs"

pids=()
for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
  CUDA_VISIBLE_DEVICES="${gpu_ids[shard_index]}" "${SAM3_PYTHON}" \
    scripts/mask/generate_libero_sam3_masks.py \
    --data-root "${DATA_ROOT}" \
    --output-dir "${OUTPUT_ROOT}/shard-${shard_index}" \
    --prompt-map "${PROMPT_MAP}" \
    --sam-version "${SAM_VERSION}" \
    --checkpoint "${SAM3_CHECKPOINT}" \
    --checkpoint-source "${CHECKPOINT_SOURCE}" \
    --num-shards "${NUM_GPUS}" \
    --shard-index "${shard_index}" \
    "${selection_args[@]}" \
    >"${OUTPUT_ROOT}/logs/shard-${shard_index}.log" 2>&1 &
  pids+=("$!")
done

cleanup() {
  for pid in "${pids[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

failed_shards=()
for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
  if ! wait "${pids[shard_index]}"; then
    if [ -f "${OUTPUT_ROOT}/shard-${shard_index}/selection_complete.json" ]; then
      echo "Shard ${shard_index} exited non-zero after completing its selection; continuing to merge." >&2
    else
      failed_shards+=("${shard_index}")
    fi
  fi
done
trap - EXIT INT TERM
if [ "${#failed_shards[@]}" -gt 0 ]; then
  echo "Shard generation failed before durable completion: ${failed_shards[*]}" >&2
  exit 1
fi

shard_args=()
for ((shard_index = 0; shard_index < NUM_GPUS; shard_index++)); do
  shard_args+=(--shard-dir "${OUTPUT_ROOT}/shard-${shard_index}")
done
merge_args=(
  "${shard_args[@]}"
  --output-dir "${OUTPUT_ROOT}/merged"
  --overwrite
)
if [ "${ALLOW_INCOMPLETE_MERGE}" = "1" ]; then
  merge_args+=(--allow-incomplete)
fi
"${SAM3_PYTHON}" scripts/mask/merge_mask_shards.py "${merge_args[@]}"

audit_args=(
  --store "${OUTPUT_ROOT}/merged" \
  --output "${OUTPUT_ROOT}/merged/audit.json" \
  --min-valid-fraction "${AUDIT_MIN_VALID_FRACTION}"
)
if [ "${REQUIRE_COMPLETE_AUDIT}" = "1" ]; then
  audit_args+=(--require-complete)
fi
set +e
"${SAM3_PYTHON}" scripts/mask/audit_mask_store.py "${audit_args[@]}"
audit_status=$?
set -e
if [ "${audit_status}" -ne 0 ] && [ "${ALLOW_AUDIT_FAILURE}" != "1" ]; then
  exit "${audit_status}"
fi
if [ "${audit_status}" -ne 0 ]; then
  echo "Pilot audit reported quality-gate failures; inspect ${OUTPUT_ROOT}/merged/audit.json."
fi
