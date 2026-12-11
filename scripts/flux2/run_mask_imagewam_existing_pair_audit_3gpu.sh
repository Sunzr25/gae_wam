#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

imagewam_require_env DATA_ROOT
imagewam_require_env FLUX2_SRC

PAIR_ID="${PAIR_ID:-maskwam-imagewam-pair-s500-seed42-r1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
PAIR_ROOT="${PAIR_ROOT:-${OUTPUT_ROOT}/mask_imagewam/matched_short/${PAIR_ID}}"
STEPS="${STEPS:-500}"
SEED="${SEED:-42}"
EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"
PYTHON_BIN="${PYTHON_BIN:-python}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
RGB_RUN="${PAIR_ROOT}/rgb"
MASK_RUN="${PAIR_ROOT}/mask"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"
DATASET_STATS="${DATASET_STATS:-${RGB_RUN}/dataset_stats.json}"

if ! [[ "${EVAL_SAMPLES}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${EVAL_INFERENCE_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_SAMPLES and EVAL_INFERENCE_STEPS must be positive integers." >&2
  exit 2
fi
for path in \
  "${RGB_RUN}/config.yaml" \
  "${MASK_RUN}/config.yaml" \
  "${RGB_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${DATASET_STATS}" \
  "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  if [ ! -f "${path}" ]; then
    echo "Required recovery input is missing: ${path}" >&2
    exit 2
  fi
done

GPU_COUNT="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [ "${DRY_RUN:-false}" != "true" ] && [ "${GPU_COUNT}" -lt 3 ]; then
  echo "Parallel audit recovery requires at least 3 visible GPUs; got ${GPU_COUNT}." >&2
  echo "Request an 8-GPU job and rerun this same command." >&2
  exit 2
fi

if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2)
fi
if [ "${#GPU_IDS[@]}" -lt 3 ]; then
  if [ "${DRY_RUN:-false}" = "true" ]; then
    GPU_IDS=(0 1 2)
  else
    echo "Need at least 3 entries in CUDA_VISIBLE_DEVICES for parallel recovery." >&2
    exit 2
  fi
fi

mkdir -p "${PAIR_ROOT}/logs"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
imagewam_print_config PAIR_ID PAIR_ROOT STEPS SEED EVAL_SAMPLES EVAL_INFERENCE_STEPS GEOMETRY_SIDECAR_DIR
echo "[audit-recovery] reusing completed RGB/Mask checkpoints; no training will run"

run_audit() {
  local label="$1"
  local run_dir="$2"
  local provider="$3"
  local gpu_id="$4"
  local report="${run_dir}/editing_audit/${provider}.json"
  echo "[audit-recovery:start] ${label} gpu=${gpu_id} provider=${provider}"
  env \
    -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT \
    -u TORCHELASTIC_RUN_ID -u TORCHELASTIC_RESTART_COUNT \
    -u TORCHELASTIC_MAX_RESTARTS -u TORCHELASTIC_ERROR_FILE \
    -u PMI_RANK -u PMI_SIZE -u PMI_LOCAL_RANK \
    -u OMPI_COMM_WORLD_RANK -u OMPI_COMM_WORLD_SIZE \
    -u OMPI_COMM_WORLD_LOCAL_RANK -u OMPI_COMM_WORLD_LOCAL_SIZE \
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    "${PYTHON_BIN}" scripts/analysis/evaluate_mask_imagewam_endpoint.py \
      --config "${run_dir}/config.yaml" \
      --checkpoint "${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
      --output "${report}" \
      --dataset-stats "${DATASET_STATS}" \
      --geometry-sidecar-dir "${GEOMETRY_SIDECAR_DIR}" \
      --mask-provider "${provider}" \
      --calibrated-geometry required \
      --geometry-eligible-samples "${EVAL_SAMPLES}" \
      --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
      --seed "${SEED}" \
      --device cuda:0 \
      --visualization-dir "${run_dir}/editing_audit/${provider}_visualizations" \
      2>&1 | tee "${PAIR_ROOT}/logs/${label}_recovery.log"
}

if [ "${DRY_RUN:-false}" = "true" ]; then
  printf '[dry-run] audit rgb mask-free on GPU %s\n' "${GPU_IDS[0]}"
  printf '[dry-run] audit mask mask-free on GPU %s\n' "${GPU_IDS[1]}"
  printf '[dry-run] audit mask current-mask oracle on GPU %s\n' "${GPU_IDS[2]}"
  exit 0
fi

run_audit rgb_mask_free "${RGB_RUN}" none "${GPU_IDS[0]}" &
pid_rgb=$!
run_audit mask_mask_free "${MASK_RUN}" none "${GPU_IDS[1]}" &
pid_mask=$!
run_audit mask_current_mask_oracle "${MASK_RUN}" dataset "${GPU_IDS[2]}" &
pid_oracle=$!

failed=0
for pid in "${pid_rgb}" "${pid_mask}" "${pid_oracle}"; do
  if ! wait "${pid}"; then
    failed=1
  fi
done
if [ "${failed}" -ne 0 ]; then
  echo "At least one parallel endpoint audit failed; inspect *_recovery.log." >&2
  exit 3
fi

"${PYTHON_BIN}" scripts/analysis/compare_mask_imagewam_endpoint_audits.py \
  --rgb "${RGB_RUN}/editing_audit/none.json" \
  --mask "${MASK_RUN}/editing_audit/none.json" \
  --mask-oracle "${MASK_RUN}/editing_audit/dataset.json" \
  --output "${PAIR_ROOT}/editing_audit_comparison.json" \
  2>&1 | tee "${PAIR_ROOT}/logs/comparison_recovery.log"

echo "[audit-recovery:done] ${PAIR_ROOT}/editing_audit_comparison.json"
