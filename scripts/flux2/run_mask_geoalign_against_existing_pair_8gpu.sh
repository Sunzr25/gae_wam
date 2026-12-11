#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


AMBIENT_DRY_RUN="${DRY_RUN:-<unset>}"
GEOALIGN_DRY_RUN="${GEOALIGN_DRY_RUN:-false}"
case "${GEOALIGN_DRY_RUN}" in
  true|false) ;;
  *) echo "GEOALIGN_DRY_RUN must be true or false, got ${GEOALIGN_DRY_RUN}." >&2; exit 2 ;;
esac
export DRY_RUN="${GEOALIGN_DRY_RUN}"

imagewam_require_env DATA_ROOT
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

PAIR_ID="${PAIR_ID:-maskwam-imagewam-pair-s500-seed42-r1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
PAIR_ROOT="${PAIR_ROOT:-${OUTPUT_ROOT}/mask_imagewam/matched_short/${PAIR_ID}}"
RGB_RUN="${PAIR_ROOT}/rgb"
MASK_RUN="${PAIR_ROOT}/mask"
GEO_RUN="${PAIR_ROOT}/mask_geoalign"
NUM_GPUS="${NUM_GPUS:-8}"
STEPS="${STEPS:-500}"
SEED="${SEED:-42}"
EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"
MODE="${MODE:-train_and_audit}"
ZERO_STAGE="${ZERO_STAGE:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt}"
DATASET_STATS="${DATASET_STATS:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/dataset_stats.json}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"

case "${MODE}" in
  train_and_audit|audit_only) ;;
  *) echo "MODE must be train_and_audit or audit_only." >&2; exit 2 ;;
esac
if [ "${NUM_GPUS}" -ne 8 ]; then
  echo "This matched proof is preregistered for NUM_GPUS=8, got ${NUM_GPUS}." >&2
  exit 2
fi
if [ "${STEPS}" -ne 500 ] || [ "${SEED}" -ne 42 ]; then
  echo "Existing baselines use STEPS=500 and SEED=42; refusing unmatched values." >&2
  exit 2
fi

for path in \
  "${RGB_RUN}/config.yaml" \
  "${MASK_RUN}/config.yaml" \
  "${RGB_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${DATASET_STATS}" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" \
  "${ACTION_INIT}" \
  "${BASE_CHECKPOINT}" \
  "${MASK_SIDECAR_DIR}/manifest.json" \
  "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  if [ ! -f "${path}" ]; then
    echo "Required matched-proof input is missing: ${path}" >&2
    exit 2
  fi
done
if [ ! -d "${QWEN_CACHE_DIR}" ]; then
  echo "Qwen cache directory is missing: ${QWEN_CACHE_DIR}" >&2
  exit 2
fi
CACHE_COUNT="$(find "${QWEN_CACHE_DIR}" -maxdepth 1 -type f -name '*.qwen3_flux2_len512.pt' | wc -l)"
if [ "${CACHE_COUNT}" -ne 40 ]; then
  echo "Expected 40 Qwen len512 cache files, got ${CACHE_COUNT}." >&2
  exit 2
fi
FREE_GIB="$(( $(df -Pk "${PAIR_ROOT}" | awk 'NR==2 {print $4}') / 1024 / 1024 ))"
if [ "${MODE}" = "train_and_audit" ] && [ "${FREE_GIB}" -lt "${MIN_FREE_GIB}" ]; then
  echo "Need ${MIN_FREE_GIB} GiB free for GeoAlign training; found ${FREE_GIB}." >&2
  exit 2
fi
if [ "${MODE}" = "train_and_audit" ] && [ -e "${GEO_RUN}" ]; then
  echo "GeoAlign output already exists; refusing overwrite: ${GEO_RUN}" >&2
  echo "If its step-500 checkpoint is complete, rerun with MODE=audit_only." >&2
  exit 2
fi
if [ "${MODE}" = "audit_only" ] && [ ! -f "${GEO_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]; then
  echo "MODE=audit_only requires completed GeoAlign checkpoint: ${GEO_RUN}" >&2
  exit 2
fi

mkdir -p "${PAIR_ROOT}/logs"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
imagewam_print_config PAIR_ID PAIR_ROOT GEO_RUN MODE NUM_GPUS STEPS SEED EVAL_SAMPLES EVAL_INFERENCE_STEPS AMBIENT_DRY_RUN GEOALIGN_DRY_RUN DRY_RUN

imagewam_run "${PYTHON_BIN}" scripts/analysis/audit_mask_geoalign_three_arm_contract.py \
  --rgb "${RGB_RUN}/config.yaml" \
  --mask "${MASK_RUN}/config.yaml" \
  --output "${PAIR_ROOT}/contract_baselines_preflight.json"
if [ "${DRY_RUN}" != "true" ] && [ ! -s "${PAIR_ROOT}/contract_baselines_preflight.json" ]; then
  echo "Baseline contract preflight returned without producing its report." >&2
  exit 3
fi

if [ "${MODE}" = "train_and_audit" ]; then
  echo "[geoalign-train] training only the new arm; RGB/Mask checkpoints are reused"
  imagewam_run env \
    TASK=libero_flux2_klein_4b_mask_geoalign_smoke_imagewam \
    RUN_ID="${PAIR_ID}-mask_geoalign" \
    ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
      "model.flux2_src_path=${FLUX2_SRC}" \
      "model.flux2_model_path=${FLUX2_MODEL_PATH}" \
      "model.ae_model_path=${FLUX2_AE_MODEL_PATH}" \
      "model.action_dit_pretrained_path=${ACTION_INIT}" \
      "data.train.dataset_dirs=${DATASET_DIRS}" \
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}" \
      "data.train.pretrained_norm_stats=${DATASET_STATS}" \
      "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}" \
      "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}" \
      "data.train.processor.geometry_required=true" \
      "resume=${BASE_CHECKPOINT}" \
      "output_dir=${GEO_RUN}" \
      "max_steps=${STEPS}" \
      "save_every=${STEPS}" \
      "eval_every=0" \
      "seed=${SEED}" \
      "wandb.enabled=false" \
      "tensorboard.enabled=true" \
      2>&1 | tee "${PAIR_ROOT}/logs/mask_geoalign_train.log"
fi

if [ "${DRY_RUN:-false}" = "true" ]; then
  echo "[dry-run] would audit final three-arm config, run five parallel audits, and compare"
  exit 0
fi
if [ ! -f "${GEO_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]; then
  echo "GeoAlign training finished without expected checkpoint." >&2
  exit 3
fi

"${PYTHON_BIN}" scripts/analysis/audit_mask_geoalign_three_arm_contract.py \
  --rgb "${RGB_RUN}/config.yaml" \
  --mask "${MASK_RUN}/config.yaml" \
  --geo "${GEO_RUN}/config.yaml" \
  --output "${PAIR_ROOT}/contract_three_arm_final.json" \
  2>&1 | tee "${PAIR_ROOT}/logs/contract_three_arm_final.log"

GPU_COUNT="$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')"
if [ "${GPU_COUNT}" -lt 5 ]; then
  echo "Parallel three-arm audit requires at least 5 visible GPUs; got ${GPU_COUNT}." >&2
  exit 2
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4)
fi
if [ "${#GPU_IDS[@]}" -lt 5 ]; then
  echo "Need at least 5 entries in CUDA_VISIBLE_DEVICES." >&2
  exit 2
fi

run_audit() {
  local label="$1"
  local run_dir="$2"
  local provider="$3"
  local gpu_id="$4"
  local report="${run_dir}/editing_audit/${provider}.json"
  echo "[three-arm-audit:start] ${label} gpu=${gpu_id} provider=${provider}"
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
      2>&1 | tee "${PAIR_ROOT}/logs/${label}.log"
}

run_audit rgb_mask_free "${RGB_RUN}" none "${GPU_IDS[0]}" & pid0=$!
run_audit mask_mask_free "${MASK_RUN}" none "${GPU_IDS[1]}" & pid1=$!
run_audit mask_current_mask_oracle "${MASK_RUN}" dataset "${GPU_IDS[2]}" & pid2=$!
run_audit geoalign_mask_free "${GEO_RUN}" none "${GPU_IDS[3]}" & pid3=$!
run_audit geoalign_current_mask_oracle "${GEO_RUN}" dataset "${GPU_IDS[4]}" & pid4=$!

failed=0
for pid in "${pid0}" "${pid1}" "${pid2}" "${pid3}" "${pid4}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [ "${failed}" -ne 0 ]; then
  echo "At least one parallel audit failed; inspect ${PAIR_ROOT}/logs/*.log." >&2
  exit 4
fi

"${PYTHON_BIN}" scripts/analysis/compare_mask_imagewam_endpoint_audits.py \
  --rgb "${RGB_RUN}/editing_audit/none.json" \
  --mask "${MASK_RUN}/editing_audit/none.json" \
  --mask-oracle "${MASK_RUN}/editing_audit/dataset.json" \
  --geoalign "${GEO_RUN}/editing_audit/none.json" \
  --geoalign-oracle "${GEO_RUN}/editing_audit/dataset.json" \
  --output "${PAIR_ROOT}/editing_audit_comparison_three_arm.json" \
  2>&1 | tee "${PAIR_ROOT}/logs/comparison_three_arm.log"

echo "[three-arm:done] ${PAIR_ROOT}/editing_audit_comparison_three_arm.json"
