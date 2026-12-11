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

NUM_GPUS="${NUM_GPUS:-${GPU_PER_NODE:-8}}"
STEPS="${STEPS:-500}"
SEED="${SEED:-42}"
EVAL_SAMPLES="${EVAL_SAMPLES:-16}"
EVAL_INFERENCE_STEPS="${EVAL_INFERENCE_STEPS:-10}"
EVAL_SELECTION="${EVAL_SELECTION:-geometry_eligible}"
INCLUDE_FUTURE_MASK="${INCLUDE_FUTURE_MASK:-false}"
INCLUDE_GEOALIGN="${INCLUDE_GEOALIGN:-false}"
PAIR_ID="${PAIR_ID:-maskwam-imagewam-pair-s${STEPS}-seed${SEED}-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/runs}"
PAIR_ROOT="${PAIR_ROOT:-${OUTPUT_ROOT}/mask_imagewam/matched_short/${PAIR_ID}}"
MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"
ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt}"
DATASET_STATS="${DATASET_STATS:-${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/dataset_stats.json}"
MIN_FREE_GIB="${MIN_FREE_GIB:-100}"
PYTHON_BIN="${PYTHON_BIN:-python}"
ZERO_STAGE="${ZERO_STAGE:-1}"

if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "NUM_GPUS must be a positive integer, got ${NUM_GPUS}." >&2
  exit 2
fi
if ! [[ "${STEPS}" =~ ^[1-9][0-9]*$ ]] || [ "${STEPS}" -gt 1000 ]; then
  echo "STEPS must be an integer in [1,1000] for this short mechanism pipeline, got ${STEPS}." >&2
  exit 2
fi
if ! [[ "${EVAL_SAMPLES}" =~ ^[1-9][0-9]*$ ]] || ! [[ "${EVAL_INFERENCE_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "EVAL_SAMPLES and EVAL_INFERENCE_STEPS must be positive integers." >&2
  exit 2
fi
case "${EVAL_SELECTION}" in
  geometry_eligible|uniform_random) ;;
  *) echo "EVAL_SELECTION must be geometry_eligible or uniform_random." >&2; exit 2 ;;
esac
case "${INCLUDE_FUTURE_MASK}" in
  true|false) ;;
  *) echo "INCLUDE_FUTURE_MASK must be true or false." >&2; exit 2 ;;
esac
case "${INCLUDE_GEOALIGN}" in
  true|false) ;;
  *) echo "INCLUDE_GEOALIGN must be true or false." >&2; exit 2 ;;
esac

for path in "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" "${ACTION_INIT}" "${BASE_CHECKPOINT}" "${DATASET_STATS}"; do
  if [ ! -f "${path}" ]; then
    echo "Required file is missing: ${path}" >&2
    exit 2
  fi
done
if [ ! -d "${MASK_SIDECAR_DIR}" ] || [ ! -f "${MASK_SIDECAR_DIR}/manifest.json" ]; then
  echo "Complete LIBERO mask sidecar is missing: ${MASK_SIDECAR_DIR}" >&2
  exit 2
fi
if [ ! -d "${GEOMETRY_SIDECAR_DIR}" ] || [ ! -f "${GEOMETRY_SIDECAR_DIR}/manifest.json" ]; then
  echo "Complete LIBERO geometry sidecar is missing: ${GEOMETRY_SIDECAR_DIR}" >&2
  exit 2
fi
"${PYTHON_BIN}" - "${MASK_SIDECAR_DIR}/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if manifest.get("format") != "packed_frames_v1" or manifest.get("status") != "complete":
    raise SystemExit(
        "Mask manifest must be packed_frames_v1/status=complete; got "
        f"format={manifest.get('format')!r} status={manifest.get('status')!r}."
    )
PY
"${PYTHON_BIN}" - "${GEOMETRY_SIDECAR_DIR}/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if manifest.get("format") != "target_geometry_v1" or manifest.get("status") != "complete":
    raise SystemExit(
        "Geometry manifest must be target_geometry_v1/status=complete; got "
        f"format={manifest.get('format')!r} status={manifest.get('status')!r}."
    )
if int(manifest.get("num_cameras", -1)) != 2:
    raise SystemExit("Matched LIBERO audit requires exactly two calibrated cameras.")
PY
if [ ! -d "${QWEN_CACHE_DIR}" ]; then
  echo "Qwen cache directory is missing: ${QWEN_CACHE_DIR}" >&2
  exit 2
fi
CACHE_COUNT="$(find "${QWEN_CACHE_DIR}" -maxdepth 1 -type f -name '*.qwen3_flux2_len512.pt' | wc -l)"
if [ "${CACHE_COUNT}" -ne 40 ]; then
  echo "Expected 40 Qwen len512 cache files in ${QWEN_CACHE_DIR}, got ${CACHE_COUNT}." >&2
  exit 2
fi
FREE_GIB="$(( $(df -Pk "${OUTPUT_ROOT}" | awk 'NR==2 {print $4}') / 1024 / 1024 ))"
if [ "${FREE_GIB}" -lt "${MIN_FREE_GIB}" ]; then
  echo "Refusing paired training: ${OUTPUT_ROOT} has ${FREE_GIB} GiB free; need ${MIN_FREE_GIB} GiB." >&2
  exit 2
fi
if [ -e "${PAIR_ROOT}" ]; then
  echo "PAIR_ROOT already exists; choose a fresh PAIR_ID to avoid overwriting: ${PAIR_ROOT}" >&2
  exit 2
fi
mkdir -p "${PAIR_ROOT}/logs"

DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"
STEP_TAG="$(printf 'step_%06d' "${STEPS}")"
RGB_RUN="${PAIR_ROOT}/rgb"
MASK_RUN="${PAIR_ROOT}/mask"
FUTURE_RUN="${PAIR_ROOT}/future_mask_only"
GEOALIGN_RUN="${PAIR_ROOT}/mask_geoalign"

export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
imagewam_print_config PAIR_ID PAIR_ROOT NUM_GPUS STEPS SEED EVAL_SAMPLES EVAL_INFERENCE_STEPS EVAL_SELECTION INCLUDE_FUTURE_MASK INCLUDE_GEOALIGN GEOMETRY_SIDECAR_DIR
echo "[matched-contract] init=${BASE_CHECKPOINT} data=${DATASET_DIRS} global_batch=$((NUM_GPUS * 8)) lr=5e-5 seed=${SEED} augmentation=libero_mask_pair"
echo "[matched-contract] train: rgb vs mask(dropout=0.5,joint future-mask); primary audit mask_provider=none; dataset mask is oracle-only"

run_train_arm() {
  local arm="$1"
  local task="$2"
  local run_dir="$3"
  echo "[matched-train] arm=${arm} task=${task} output=${run_dir}"
  imagewam_run env \
    TASK="${task}" \
    RUN_ID="${PAIR_ID}-${arm}" \
    ZERO_STAGE="${ZERO_STAGE}" \
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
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
      "output_dir=${run_dir}" \
      "max_steps=${STEPS}" \
      "save_every=${STEPS}" \
      "eval_every=0" \
      "seed=${SEED}" \
      "wandb.enabled=false" \
      "tensorboard.enabled=true" 2>&1 | tee "${PAIR_ROOT}/logs/${arm}_train.log"
  if [ "${DRY_RUN:-false}" != "true" ] && [ ! -f "${run_dir}/checkpoints/weights/${STEP_TAG}.pt" ]; then
    echo "Training finished without expected checkpoint: ${run_dir}/checkpoints/weights/${STEP_TAG}.pt" >&2
    exit 3
  fi
}

run_endpoint_audit() {
  local arm="$1"
  local run_dir="$2"
  local provider="$3"
  local report="${run_dir}/editing_audit/${provider}.json"
  local -a selection_args
  if [ "${EVAL_SELECTION}" = "geometry_eligible" ]; then
    selection_args=(--geometry-eligible-samples "${EVAL_SAMPLES}")
  else
    selection_args=(--num-samples "${EVAL_SAMPLES}")
  fi
  echo "[matched-audit] arm=${arm} mask_provider=${provider} report=${report}"
  imagewam_run "${PYTHON_BIN}" scripts/analysis/evaluate_mask_imagewam_endpoint.py \
    --config "${run_dir}/config.yaml" \
    --checkpoint "${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    --output "${report}" \
    --dataset-stats "${DATASET_STATS}" \
    --mask-provider "${provider}" \
    --calibrated-geometry required \
    "${selection_args[@]}" \
    --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
    --seed "${SEED}" \
    --device cuda:0 \
    --visualization-dir "${run_dir}/editing_audit/${provider}_visualizations" 2>&1 | tee "${PAIR_ROOT}/logs/${arm}_audit.log"
}

run_train_arm rgb libero_flux2_klein_4b_mask_matched_rgb_smoke_imagewam "${RGB_RUN}"
run_train_arm mask libero_flux2_klein_4b_mask_matched_full_smoke_imagewam "${MASK_RUN}"
if [ "${INCLUDE_GEOALIGN}" = "true" ]; then
  run_train_arm mask_geoalign libero_flux2_klein_4b_mask_geoalign_smoke_imagewam "${GEOALIGN_RUN}"
fi
run_endpoint_audit rgb "${RGB_RUN}" none
run_endpoint_audit mask_mask_free "${MASK_RUN}" none
run_endpoint_audit mask_current_mask_oracle "${MASK_RUN}" dataset
if [ "${INCLUDE_GEOALIGN}" = "true" ]; then
  run_endpoint_audit mask_geoalign_mask_free "${GEOALIGN_RUN}" none
  run_endpoint_audit mask_geoalign_current_mask_oracle "${GEOALIGN_RUN}" dataset
fi

COMPARE_ARGS=(
  --rgb "${RGB_RUN}/editing_audit/none.json"
  --mask "${MASK_RUN}/editing_audit/none.json"
  --mask-oracle "${MASK_RUN}/editing_audit/dataset.json"
  --output "${PAIR_ROOT}/editing_audit_comparison.json"
)
if [ "${INCLUDE_FUTURE_MASK}" = "true" ]; then
  run_train_arm future_mask_only libero_flux2_klein_4b_mask_matched_future_smoke_imagewam "${FUTURE_RUN}"
  run_endpoint_audit future_mask_only "${FUTURE_RUN}" none
  COMPARE_ARGS+=(--future "${FUTURE_RUN}/editing_audit/none.json")
fi
if [ "${INCLUDE_GEOALIGN}" = "true" ]; then
  COMPARE_ARGS+=(
    --geoalign "${GEOALIGN_RUN}/editing_audit/none.json"
    --geoalign-oracle "${GEOALIGN_RUN}/editing_audit/dataset.json"
  )
fi
imagewam_run "${PYTHON_BIN}" scripts/analysis/compare_mask_imagewam_endpoint_audits.py "${COMPARE_ARGS[@]}" \
  2>&1 | tee "${PAIR_ROOT}/logs/comparison.log"

echo "[matched-done] ${PAIR_ROOT}/editing_audit_comparison.json"
