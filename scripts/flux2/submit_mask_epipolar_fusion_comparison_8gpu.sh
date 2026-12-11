#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${REPO_ROOT}"

PYTHON_BIN="/data/user/mask3dimagewam/.target3d_venv/bin/python"
DATA_ROOT="/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2"
MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
FLUX2_SRC="/data/user/gae_wam/ImageWAM/third_party/flux2"
FLUX2_MODEL_PATH="${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors"
FLUX2_AE_MODEL_PATH="${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt"
BASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/model.pt"
DATASET_STATS="${MODEL_ROOT}/imagewam_release/libero/flux2_klein_4b/dataset_stats.json"
MASK_SIDECAR_DIR="${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged"
GEOMETRY_SIDECAR_DIR="${DATA_ROOT}/libero_target_geometry_v1_pseudo"
QWEN_CACHE_DIR="${DATA_ROOT}/flux2_qwen3_cache_4b_len512"

PAIR_ID="maskwam-imagewam-pair-s500-seed42-r1"
PAIR_ROOT="${OUTPUT_ROOT}/mask_imagewam/matched_short/${PAIR_ID}"
RGB_RUN="${PAIR_ROOT}/rgb"
MASK_RUN="${PAIR_ROOT}/mask"
GEOALIGN_RUN="${PAIR_ROOT}/mask_geoalign"
FUSION_RUN="${PAIR_ROOT}/mask_epipolar_fusion_v1"
STEPS=500
SEED=42
NUM_GPUS=8
EVAL_SAMPLES=16
EVAL_INFERENCE_STEPS=10
STEP_TAG="step_000500"
DATASET_DIRS="[${DATA_ROOT}/libero_spatial_no_noops_lerobot,${DATA_ROOT}/libero_object_no_noops_lerobot,${DATA_ROOT}/libero_goal_no_noops_lerobot,${DATA_ROOT}/libero_10_no_noops_lerobot]"

export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
EPIFUSION_DRY_RUN="${EPIFUSION_DRY_RUN:-false}"
case "${EPIFUSION_DRY_RUN}" in
  true|false) ;;
  *) echo "EPIFUSION_DRY_RUN must be true or false." >&2; exit 2 ;;
esac

export DRY_RUN="${EPIFUSION_DRY_RUN}"

for path in \
  "${RGB_RUN}/config.yaml" \
  "${MASK_RUN}/config.yaml" \
  "${RGB_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${MASK_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${RGB_RUN}/editing_audit/none.json" \
  "${MASK_RUN}/editing_audit/none.json" \
  "${MASK_RUN}/editing_audit/dataset.json" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}" \
  "${ACTION_INIT}" \
  "${BASE_CHECKPOINT}" \
  "${DATASET_STATS}" \
  "${MASK_SIDECAR_DIR}/manifest.json" \
  "${GEOMETRY_SIDECAR_DIR}/manifest.json"; do
  if [ ! -f "${path}" ]; then
    echo "[epifusion:error] required input is missing: ${path}" >&2
    exit 2
  fi
done
if [ ! -d "${QWEN_CACHE_DIR}" ]; then
  echo "[epifusion:error] Qwen cache is missing: ${QWEN_CACHE_DIR}" >&2
  exit 2
fi
if [ "$(find "${QWEN_CACHE_DIR}" -maxdepth 1 -type f -name '*.qwen3_flux2_len512.pt' | wc -l)" -ne 40 ]; then
  echo "[epifusion:error] expected exactly 40 Qwen cache files." >&2
  exit 2
fi
FREE_GIB="$(( $(df -Pk "${PAIR_ROOT}" | awk 'NR==2 {print $4}') / 1024 / 1024 ))"
if [ "${FREE_GIB}" -lt 100 ]; then
  echo "[epifusion:error] need at least 100 GiB free, found ${FREE_GIB}." >&2
  exit 2
fi

mkdir -p "${PAIR_ROOT}/logs"
cd "${REPO_ROOT}"
if [ ! -f "${FUSION_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]; then
  if [ -e "${FUSION_RUN}" ]; then
    echo "[epifusion:error] partial output exists without final checkpoint: ${FUSION_RUN}" >&2
    exit 2
  fi
  echo "[epifusion:train] run=${FUSION_RUN} gpus=${NUM_GPUS} steps=${STEPS}"
  imagewam_run env \
    TASK=libero_flux2_klein_4b_mask_epipolar_fusion_smoke_imagewam \
    RUN_ID="${PAIR_ID}-mask_epipolar_fusion_v1" \
    ZERO_STAGE=1 \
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
      "output_dir=${FUSION_RUN}" \
      "max_steps=${STEPS}" \
      "save_every=${STEPS}" \
      "eval_every=0" \
      "seed=${SEED}" \
      "wandb.enabled=false" \
      "tensorboard.enabled=true" \
      2>&1 | tee "${PAIR_ROOT}/logs/mask_epipolar_fusion_train.log"
fi

if [ "${DRY_RUN}" = "true" ]; then
  echo "[epifusion:dry-run] train command validated; audits would follow the checkpoint."
  exit 0
fi

if [ ! -f "${FUSION_RUN}/checkpoints/weights/${STEP_TAG}.pt" ]; then
  echo "[epifusion:error] training ended without ${STEP_TAG}.pt" >&2
  exit 3
fi

"${PYTHON_BIN}" scripts/analysis/audit_mask_epipolar_fusion_contract.py \
  --mask "${MASK_RUN}/config.yaml" \
  --fusion "${FUSION_RUN}/config.yaml" \
  --output "${PAIR_ROOT}/contract_epipolar_fusion_final.json" \
  2>&1 | tee "${PAIR_ROOT}/logs/contract_epipolar_fusion_final.log"

if [ "$("${PYTHON_BIN}" -c 'import torch; print(torch.cuda.device_count())')" -lt 2 ]; then
  echo "[epifusion:error] endpoint audit requires at least two visible GPUs." >&2
  exit 2
fi
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1)
fi

run_audit() {
  local provider="$1"
  local gpu_id="$2"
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
      --config "${FUSION_RUN}/config.yaml" \
      --checkpoint "${FUSION_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
      --output "${FUSION_RUN}/editing_audit/${provider}.json" \
      --dataset-stats "${DATASET_STATS}" \
      --geometry-sidecar-dir "${GEOMETRY_SIDECAR_DIR}" \
      --mask-provider "${provider}" \
      --calibrated-geometry required \
      --geometry-eligible-samples "${EVAL_SAMPLES}" \
      --num-inference-steps "${EVAL_INFERENCE_STEPS}" \
      --seed "${SEED}" \
      --device cuda:0 \
      --visualization-dir "${FUSION_RUN}/editing_audit/${provider}_visualizations" \
      2>&1 | tee "${PAIR_ROOT}/logs/epifusion_${provider}.log"
}

run_audit none "${GPU_IDS[0]}" & pid0=$!
run_audit dataset "${GPU_IDS[1]}" & pid1=$!
failed=0
for pid in "${pid0}" "${pid1}"; do
  if ! wait "${pid}"; then failed=1; fi
done
if [ "${failed}" -ne 0 ]; then
  echo "[epifusion:error] endpoint audit failed; inspect ${PAIR_ROOT}/logs." >&2
  exit 4
fi

COMPARE_ARGS=(
  --rgb "${RGB_RUN}/editing_audit/none.json"
  --mask "${MASK_RUN}/editing_audit/none.json"
  --mask-oracle "${MASK_RUN}/editing_audit/dataset.json"
  --fusion "${FUSION_RUN}/editing_audit/none.json"
  --fusion-oracle "${FUSION_RUN}/editing_audit/dataset.json"
  --output "${PAIR_ROOT}/editing_audit_comparison_epipolar_fusion.json"
)
if [ -f "${GEOALIGN_RUN}/editing_audit/none.json" ] && [ -f "${GEOALIGN_RUN}/editing_audit/dataset.json" ]; then
  COMPARE_ARGS+=(
    --geoalign "${GEOALIGN_RUN}/editing_audit/none.json"
    --geoalign-oracle "${GEOALIGN_RUN}/editing_audit/dataset.json"
  )
fi
"${PYTHON_BIN}" scripts/analysis/compare_mask_imagewam_endpoint_audits.py \
  "${COMPARE_ARGS[@]}" \
  2>&1 | tee "${PAIR_ROOT}/logs/comparison_epipolar_fusion.log"

echo "[epifusion:done] ${PAIR_ROOT}/editing_audit_comparison_epipolar_fusion.json"
