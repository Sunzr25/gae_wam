#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export RUN_ID="${RUN_ID:-target3d-v52-conditional-minus-null-smoke1000-libero-seed${SEED:-42}-r1}"
RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
CANONICAL_BASE_CKPT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
CANONICAL_TARGET_CKPT="/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-joint-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"

if [[ "$#" -ne 0 ]]; then
  echo "[v52-smoke:error] this controlled proof accepts no positional Hydra overrides." >&2
  echo "[v52-smoke:error] unexpected argument: $1" >&2
  exit 2
fi

if [[ -n "${RESUME:-}" && "${RESUME}" != "${CANONICAL_BASE_CKPT}" ]]; then
  echo "[v52-smoke:error] inherited RESUME would violate fresh-start proof: ${RESUME}" >&2
  exit 2
fi
if [[ -n "${BASE_CKPT:-}" && "${BASE_CKPT}" != "${CANONICAL_BASE_CKPT}" ]]; then
  echo "[v52-smoke:error] inherited BASE_CKPT violates the matched-base contract: ${BASE_CKPT}" >&2
  exit 2
fi
if [[ -n "${TARGET_COMPONENT_CKPT:-}" && "${TARGET_COMPONENT_CKPT}" != "${CANONICAL_TARGET_CKPT}" ]]; then
  echo "[v52-smoke:error] inherited TARGET_COMPONENT_CKPT violates the V5 Target3D contract: ${TARGET_COMPONENT_CKPT}" >&2
  exit 2
fi

export BASE_CKPT="${CANONICAL_BASE_CKPT}"
export TARGET_COMPONENT_CKPT="${CANONICAL_TARGET_CKPT}"
export RESUME="${CANONICAL_BASE_CKPT}"
export MAX_STEPS=1000
export SAVE_EVERY=1000
export EVAL_EVERY=0
export TASK=libero_flux2_klein_4b_target3d_v51_residual_proof_imagewam

if [[ -d "${RUN_DIR}" ]] && find "${RUN_DIR}" -mindepth 1 -print -quit | grep -q .; then
  echo "[v52-smoke:error] refusing non-empty run directory: ${RUN_DIR}" >&2
  echo "[v52-smoke:error] choose a new RUN_ID (for example, increment r1 to r2)." >&2
  exit 2
fi


exec bash "${SCRIPT_DIR}/run_target3d_v51_residual_identity_smoke_libero.sh" \
  resume="${CANONICAL_BASE_CKPT}" \
  target_component_resume="${CANONICAL_TARGET_CKPT}" \
  output_dir="${RUN_DIR}" \
  max_steps=1000 \
  save_every=1000 \
  lr_scheduler_type=constant \
  warmup_steps=50 \
  target_action_learning_rate=1.0e-4 \
  model.target_module.target_action_utility_enabled=false \
  model.target_module.target_action_utility_weight=0.0 \
  model.target_module.target_action_advantage_weight=1.0 \
  model.target_module.target_action_shuffled_every=1 \
  model.target_module.target_action_shuffled_batch_size=1 \
  model.target_module.target_action_shuffled_weight=1.0 \
  model.target_module.target_action_conditional_minus_null_enabled=true \
  model.target_module.target_action_detach_target_condition=true
