#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v51-residual-identity-smoke1000-libero-seed${SEED:-42}-r1}"
export MAX_STEPS="${MAX_STEPS:-1000}"
export SAVE_EVERY="${SAVE_EVERY:-1000}"

exec bash "${SCRIPT_DIR}/run_target3d_v51_residual_proof_libero.sh" \
  lr_scheduler_type=constant \
  warmup_steps=50 \
  target_action_learning_rate=1.0e-4 \
  model.target_module.target_action_utility_enabled=false \
  model.target_module.target_action_utility_weight=0.0 \
  model.target_module.target_action_advantage_weight=1.0 \
  model.target_module.target_action_shuffled_every=1 \
  model.target_module.target_action_shuffled_batch_size=1 \
  model.target_module.target_action_shuffled_weight=1.0 \
  "$@"
