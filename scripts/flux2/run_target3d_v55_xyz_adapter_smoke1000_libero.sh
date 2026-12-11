#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
BASE_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
TARGET_COMPONENT_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1/checkpoints/weights/step_001000.pt"
TASK_NAME="libero_flux2_klein_4b_target3d_v55_xyz_adapter_warmstart_smoke_imagewam"

if [[ "$#" -ne 0 ]]; then
  echo "[v55-xyz-smoke:error] positional Hydra overrides are not accepted." >&2
  exit 2
fi

export RUN_ID="${RUN_ID:-target3d-v55-xyz-adapter-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v55-xyz-adapter-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v55-xyz-smoke:error] invalid controlled RUN_ID=${RUN_ID}" >&2
  exit 2
fi
RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"

for pair in \
  "SEED=42" \
  "ZERO_STAGE=1" \
  "OUTPUT_ROOT=${OUTPUT_ROOT}" \
  "PYTHON_BIN=/data/user/mask3dimagewam/.target3d_venv/bin/python" \
  "TASK=${TASK_NAME}" \
  "RESUME=${BASE_CKPT}" \
  "BASE_CKPT=${BASE_CKPT}" \
  "TARGET_COMPONENT_CKPT=${TARGET_COMPONENT_CKPT}" \
  "MAX_STEPS=1000" \
  "SAVE_EVERY=1000" \
  "EVAL_EVERY=0"; do
  name="${pair%%=*}"
  expected="${pair#*=}"
  if [[ -n "${!name:-}" && "${!name}" != "${expected}" ]]; then
    echo "[v55-xyz-smoke:error] inherited ${name} violates the controlled contract: ${!name}" >&2
    exit 2
  fi
  printf -v "${name}" '%s' "${expected}"
  export "${name}"
done

export WANDB_ENABLED=false
export WANDB_MODE=offline
export TENSORBOARD_ENABLED=false
export MIN_OUTPUT_FREE_GB="${MIN_OUTPUT_FREE_GB:-100}"
export OUTPUT_WRITE_PROBE_MB="${OUTPUT_WRITE_PROBE_MB:-64}"

for required in "${BASE_CKPT}" "${TARGET_COMPONENT_CKPT}"; do
  if [[ ! -s "${required}" ]]; then
    echo "[v55-xyz-smoke:error] missing or empty warm-start checkpoint: ${required}" >&2
    exit 2
  fi
done

if [[ -d "${RUN_DIR}" ]] && find "${RUN_DIR}" -mindepth 1 -print -quit | grep -q .; then
  echo "[v55-xyz-smoke:error] refusing non-empty run directory: ${RUN_DIR}" >&2
  echo "[v55-xyz-smoke:error] use the pipeline to reuse a completed run, or increment rN." >&2
  exit 2
fi

exec bash "${SCRIPT_DIR}/run_target3d_v51_residual_proof_libero.sh"

