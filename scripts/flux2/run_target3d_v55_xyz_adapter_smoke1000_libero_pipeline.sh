#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
PYTHON_BIN="/data/user/mask3dimagewam/.target3d_venv/bin/python"

export RUN_ID="${RUN_ID:-target3d-v55-xyz-adapter-smoke1000-libero-seed42-r1}"
if [[ ! "${RUN_ID}" =~ ^target3d-v55-xyz-adapter-smoke1000-libero-seed42-r[0-9]+$ ]]; then
  echo "[v55-xyz-pipeline:error] invalid controlled RUN_ID=${RUN_ID}" >&2
  exit 2
fi
if [[ "$#" -ne 0 ]]; then
  echo "[v55-xyz-pipeline:error] this entrypoint accepts no positional arguments." >&2
  exit 2
fi

export SMOKE_NAME="${RUN_ID}"
export SMOKE_RUN_DIR="${OUTPUT_ROOT}/target3d/libero/${RUN_ID}"
export SMOKE_TRAIN_SCRIPT="${SCRIPT_DIR}/run_target3d_v55_xyz_adapter_smoke1000_libero.sh"
export SMOKE_AUDIT_SCRIPT="${SCRIPT_DIR}/run_audit_target3d_v55_xyz_adapter_smoke1000_libero.sh"
export SMOKE_AUDIT_LABEL="v55-xyz-audit"
export SMOKE_REPORT_DIR="${SMOKE_RUN_DIR}/audits/v55_xyz_adapter"
export SMOKE_EXPECTED_CKPT="${SMOKE_RUN_DIR}/checkpoints/weights/step_001000.pt"
export SMOKE_TRAINER_STATE="${SMOKE_RUN_DIR}/checkpoints/state/step_001000/trainer_state.json"
export SMOKE_EXPECTED_BASE_CKPT="${OUTPUT_ROOT}/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1/checkpoints/weights/step_030000.pt"
export SMOKE_EXPECTED_REFERENCE_CONFIG="${OUTPUT_ROOT}/target3d/libero/target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1/config.yaml"
export SMOKE_EXPECTED_AUDIT_METHOD="target3d_v55_explicit_xyz_adapter"
export SMOKE_EXPECTED_STEPS=1000


export SMOKE_REQUIRED_CONTRACT_CHECKS="explicit_xyz_late_adapter_active,learned_target_tokens_excluded,target_condition_stop_gradient_active,global_continuous_weighted_mean_active,wrong_branch_stop_gradient_active,local_reference_training_active,geometry_valid_supervision_active,triangulated_reference_contract_active,high_teacher_observed"
export SMOKE_SCIENTIFIC_CHECKS="same_noise_action_advantage,action_advantage_coverage,correct_beats_shuffled,shuffled_ranking_coverage,current_reference_accuracy,teacher_reference_set_metric_coverage,teacher_reference_set_valid_coverage,teacher_reference_set_chamfer,reference_near_mask,residual_cap_not_saturated"
export SMOKE_PYTHON_BIN="${PYTHON_BIN}"
export SMOKE_EVAL_SCRIPT="${SCRIPT_DIR}/run_eval_target3d_v55_xyz_adapter_smoke_libero.sh"


export SMOKE_EVAL_ON_NO_GO=true

exec bash "${SCRIPT_DIR}/run_target3d_smoke_train_audit_pipeline.sh"

