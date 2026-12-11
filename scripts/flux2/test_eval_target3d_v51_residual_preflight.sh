#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
TEST_ROOT="$(mktemp -d /tmp/target3d-v51-eval-preflight.XXXXXX)"
trap 'rm -rf -- "${TEST_ROOT}"' EXIT

RUN_DIR="${TEST_ROOT}/run"
CHECKPOINT="${RUN_DIR}/checkpoints/weights/checkpoint.pt"
STATS="${RUN_DIR}/dataset_stats.json"
TASK_FILE="${TEST_ROOT}/tasks.list"
DRIVER="${TEST_ROOT}/fake_eval_driver.sh"
DRIVER_MARKER="${TEST_ROOT}/driver_was_called"
LOG_FILE="${TEST_ROOT}/preflight.log"
EVAL_ROOT="${TEST_ROOT}/results"

mkdir -p "$(dirname "${CHECKPOINT}")"
printf '%s' 'checkpoint-fixture' > "${CHECKPOINT}"
printf '%s\n' '{}' > "${STATS}"
printf '%s\n' \
  'model:' \
  '  target_module:' \
  '    enabled: true' \
  '    target_action_residual_enabled: true' \
  '    target_action_conditional_minus_null_enabled: true' \
  '    target_action_residual_hidden_dim: 256' \
  '    target_action_residual_num_layers: 2' \
  '    target_action_residual_num_heads: 4' \
  '    target_action_residual_cap_fraction: 0.05' \
  '    target_action_residual_base_rms_floor: 0.001' \
  '    num_tokens: 8' \
  '    token_dim: 256' \
  '    num_refine_layers: 2' \
  '    samples_per_view: 4' \
  '    rebuild_action_tokens: true' \
  '    action_geometry_embedding_enabled: true' \
  '    joint_stream_runtime_enabled: false' \
  '    target_kv_enabled: false' \
  '    target_film_enabled: false' > "${RUN_DIR}/config.yaml"
printf '%s\n' 'libero_spatial,0' > "${TASK_FILE}"
printf '%s\n' \
  '#!/usr/bin/env bash' \
  'set -euo pipefail' \
  ': > "${V51_TEST_DRIVER_MARKER:?}"' > "${DRIVER}"
chmod +x "${DRIVER}"

V51_TEST_DRIVER_MARKER="${DRIVER_MARKER}" \
PYTHON_BIN="${PYTHON_BIN}" \
V51_EVAL_DRIVER="${DRIVER}" \
V51_STAGE=proof \
V51_ACTION=all \
V51_ID=v51-preflight-contract \
TARGET3D_EXECUTE=false \
PREFLIGHT_ONLY=true \
DRY_RUN=false \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
CKPT_PATH="${CHECKPOINT}" \
DATASET_STATS_PATH="${STATS}" \
TASK_FILE="${TASK_FILE}" \
EXPECTED_TASK_COUNT=1 \
NUM_TRIALS=2 \
TRIAL_START=18 \
EVAL_ROOT="${EVAL_ROOT}" \
bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  > "${LOG_FILE}" 2>&1

if [[ -e "${DRIVER_MARKER}" ]]; then
  echo "[v51-eval-test:error] preflight invoked the evaluation driver" >&2
  exit 1
fi

STATUS_JSON="${EVAL_ROOT}/_launch/v51-preflight-contract/run_status.json"
MODE_ROOT="${EVAL_ROOT}/checkpoint"
"${PYTHON_BIN}" - "${STATUS_JSON}" "${MODE_ROOT}" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert status["run_status"] == "preflight", status
assert status["action_mode"] == "multiple", status
assert status["expected_episodes"] == 8, status
assert status["completed_episodes"] == 0, status
assert status["metadata"] == {
    "action_horizon": "16",
    "action_route": "residual",
    "future_action_routing": "false",
    "legacy_target_film": "false",
    "legacy_target_kv": "false",
    "replan_steps": "12",
    "target_action_utility_runtime_gate_enabled": "routed_only",
    "utility_auc_approved": "false",
    "v51_stage": "proof",
}, status

root = Path(sys.argv[2])
for mode in ("off", "current", "routed", "ungated"):
    path = root / f"v51-preflight-contract-{mode}" / "run_status.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    assert value["run_status"] == "preflight", (mode, value)
    assert value["action_mode"] == mode, (mode, value)
    assert value["expected_episodes"] == 2, (mode, value)
    assert value["completed_episodes"] == 0, (mode, value)
    assert value["metadata"]["action_route"] == "residual", (mode, value)
    assert value["metadata"]["legacy_target_kv"] == "false", (mode, value)
    expected_gate = "true" if mode == "routed" else "false"
    assert value["metadata"]["target_action_utility_runtime_gate_enabled"] == expected_gate, (mode, value)
PY

for mode in off current routed ungated; do
  grep -F -- "model.target_module.target_action_mode=${mode}" "${LOG_FILE}" >/dev/null
done
grep -F -- 'model.target_module.target_kv_enabled=false' "${LOG_FILE}" >/dev/null
grep -F -- 'model.target_module.target_film_enabled=false' "${LOG_FILE}" >/dev/null
grep -F -- 'model.target_module.joint_stream_runtime_enabled=false' "${LOG_FILE}" >/dev/null
grep -F -- 'model.target_module.target_action_utility_runtime_gate_enabled=true' "${LOG_FILE}" >/dev/null
grep -F -- 'model.target_module.target_action_utility_runtime_gate_enabled=false' "${LOG_FILE}" >/dev/null
grep -F -- 'model.target_module.target_action_conditional_minus_null_enabled=true' "${LOG_FILE}" >/dev/null
grep -F -- '~model.target_module.refinement_input_normalization_enabled' "${LOG_FILE}" >/dev/null
grep -F -- 'CHUNK_SIZE=1' "${LOG_FILE}" >/dev/null
grep -F -- 'MAX_TASKS_PER_GPU=1' "${LOG_FILE}" >/dev/null
grep -F -- 'ACTION_HORIZON=16' "${LOG_FILE}" >/dev/null
grep -F -- 'REPLAN_STEPS=12' "${LOG_FILE}" >/dev/null
if grep -F -- 'model.target_module.target_kv_enabled=true' "${LOG_FILE}" >/dev/null; then
  echo "[v51-eval-test:error] preflight enabled the legacy Target3D K/V route" >&2
  exit 1
fi

"${PYTHON_BIN}" - "${EVAL_ROOT}/_launch/v51-preflight-contract/checkpoint_action_contract.json" <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert report["schema_version"] == 1, report
assert report["actions"]["target_action_conditional_minus_null_enabled"] == {
    "action": "set",
    "changed": True,
    "checkpoint": True,
    "runtime_before": False,
}, report
assert report["actions"]["refinement_input_normalization_enabled"]["action"] == "delete", report
assert report["checkpoint_component_contract"] == {
    "loading_policy": "strict",
    "required_components": [
        "target_geometry_module",
        "target_action_residual_expert",
    ],
    "source": "embedded target_module_config plus resolved run config",
}, report
PY


ORPHAN_CHECKPOINT="${TEST_ROOT}/orphan/checkpoint.pt"
ORPHAN_LOG="${TEST_ROOT}/orphan.log"
ORPHAN_MARKER="${TEST_ROOT}/orphan_driver_was_called"
mkdir -p "$(dirname "${ORPHAN_CHECKPOINT}")"
printf '%s' 'orphan-checkpoint' > "${ORPHAN_CHECKPOINT}"
if V51_TEST_DRIVER_MARKER="${ORPHAN_MARKER}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  V51_EVAL_DRIVER="${DRIVER}" \
  V51_ACTION=current \
  V51_ID=v51-orphan-contract \
  TARGET3D_EXECUTE=false \
  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  CKPT_PATH="${ORPHAN_CHECKPOINT}" \
  DATASET_STATS_PATH="${STATS}" \
  TASK_FILE="${TASK_FILE}" \
  EXPECTED_TASK_COUNT=1 \
  EVAL_ROOT="${TEST_ROOT}/orphan-results" \
  bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  > "${ORPHAN_LOG}" 2>&1; then
  echo "[v51-eval-test:error] orphan checkpoint without run config was accepted" >&2
  exit 1
fi
grep -F -- 'cannot find the checkpoint run config.yaml' "${ORPHAN_LOG}" >/dev/null
if [[ -e "${ORPHAN_MARKER}" ]]; then
  echo "[v51-eval-test:error] orphan contract failure invoked the driver" >&2
  exit 1
fi


CONFLICT_CONFIG="${TEST_ROOT}/conflict/config.yaml"
CONFLICT_LOG="${TEST_ROOT}/conflict.log"
mkdir -p "$(dirname "${CONFLICT_CONFIG}")"
sed 's/target_kv_enabled: false/target_kv_enabled: true/' \
  "${RUN_DIR}/config.yaml" > "${CONFLICT_CONFIG}"
if PYTHON_BIN="${PYTHON_BIN}" \
  V51_EVAL_DRIVER="${DRIVER}" \
  V51_ACTION=current \
  V51_ID=v51-conflict-contract \
  TARGET3D_EXECUTE=false \
  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  CKPT_PATH="${CHECKPOINT}" \
  CHECKPOINT_RUN_CONFIG="${CONFLICT_CONFIG}" \
  DATASET_STATS_PATH="${STATS}" \
  TASK_FILE="${TASK_FILE}" \
  EXPECTED_TASK_COUNT=1 \
  EVAL_ROOT="${TEST_ROOT}/conflict-results" \
  bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  > "${CONFLICT_LOG}" 2>&1; then
  echo "[v51-eval-test:error] incompatible Target3D K/V contract was accepted" >&2
  exit 1
fi
grep -F -- 'checkpoint is incompatible with residual-only evaluation' "${CONFLICT_LOG}" >/dev/null

if V51_ACTION=future \
  V51_EVAL_DRIVER="${DRIVER}" \
  CKPT_PATH="${CHECKPOINT}" \
  DATASET_STATS_PATH="${STATS}" \
  TASK_FILE="${TASK_FILE}" \
  EXPECTED_TASK_COUNT=1 \
  EVAL_ROOT="${EVAL_ROOT}/invalid" \
  bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  >/dev/null 2>&1; then
  echo "[v51-eval-test:error] invalid future action mode was accepted" >&2
  exit 1
fi


APPROVAL_MARKER="${TEST_ROOT}/approval_driver_was_called"
APPROVAL_ROOT="${TEST_ROOT}/approval_results"
if V51_TEST_DRIVER_MARKER="${APPROVAL_MARKER}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  V51_EVAL_DRIVER="${DRIVER}" \
  V51_STAGE=proof \
  V51_ACTION=routed \
  V51_ID=v51-unapproved-routed \
  TARGET3D_EXECUTE=true \
  PREFLIGHT_ONLY=false \
  DRY_RUN=false \
  UTILITY_AUC_APPROVED=false \
  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  CKPT_PATH="${CHECKPOINT}" \
  DATASET_STATS_PATH="${STATS}" \
  TASK_FILE="${TASK_FILE}" \
  EXPECTED_TASK_COUNT=1 \
  NUM_TRIALS=2 \
  EVAL_ROOT="${APPROVAL_ROOT}" \
  bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  >/dev/null 2>&1; then
  echo "[v51-eval-test:error] unapproved routed execution was accepted" >&2
  exit 1
fi
if [[ -e "${APPROVAL_MARKER}" ]]; then
  echo "[v51-eval-test:error] unapproved routed execution invoked the driver" >&2
  exit 1
fi
"${PYTHON_BIN}" - "${APPROVAL_ROOT}/_launch/v51-unapproved-routed/run_status.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert status["run_status"] == "failed", status
assert status["action_mode"] == "routed", status
assert status["completed_episodes"] == 0, status
PY


SINGLE_ROOT="${TEST_ROOT}/single_results"
SINGLE_LOG="${TEST_ROOT}/single.log"
SINGLE_MARKER="${TEST_ROOT}/single_driver_was_called"
V51_TEST_DRIVER_MARKER="${SINGLE_MARKER}" \
PYTHON_BIN="${PYTHON_BIN}" \
V51_EVAL_DRIVER="${DRIVER}" \
V51_STAGE=proof \
V51_ACTION=current \
V51_ID=v51-single-current \
TARGET3D_EXECUTE=false \
CKPT_PATH="${CHECKPOINT}" \
DATASET_STATS_PATH="${STATS}" \
TASK_FILE="${TASK_FILE}" \
EXPECTED_TASK_COUNT=1 \
NUM_TRIALS=2 \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
EVAL_ROOT="${SINGLE_ROOT}" \
bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  > "${SINGLE_LOG}" 2>&1
if [[ -e "${SINGLE_MARKER}" ]]; then
  echo "[v51-eval-test:error] single-mode preflight invoked the driver" >&2
  exit 1
fi
grep -F -- 'trials=13..14' "${SINGLE_LOG}" >/dev/null
"${PYTHON_BIN}" - "${SINGLE_ROOT}/_launch/v51-single-current/run_status.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert status["run_status"] == "preflight", status
assert status["action_mode"] == "current", status
assert status["expected_episodes"] == 2, status
assert status["completed_episodes"] == 0, status
PY


CORE_ROOT="${TEST_ROOT}/core_results"
CORE_LOG="${TEST_ROOT}/core.log"
CORE_MARKER="${TEST_ROOT}/core_driver_was_called"
V51_TEST_DRIVER_MARKER="${CORE_MARKER}" \
PYTHON_BIN="${PYTHON_BIN}" \
V51_EVAL_DRIVER="${DRIVER}" \
V51_STAGE=proof \
V51_ACTION=core \
V51_ID=v51-core-contract \
TARGET3D_EXECUTE=false \
UTILITY_AUC_APPROVED=false \
CKPT_PATH="${CHECKPOINT}" \
DATASET_STATS_PATH="${STATS}" \
TASK_FILE="${TASK_FILE}" \
EXPECTED_TASK_COUNT=1 \
NUM_TRIALS=2 \
MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
EVAL_ROOT="${CORE_ROOT}" \
bash "${SCRIPT_DIR}/run_eval_target3d_v51_residual_libero_hard.sh" \
  > "${CORE_LOG}" 2>&1
if [[ -e "${CORE_MARKER}" ]]; then
  echo "[v51-eval-test:error] core preflight invoked the driver" >&2
  exit 1
fi
for mode in off current ungated; do
  grep -F -- "model.target_module.target_action_mode=${mode}" "${CORE_LOG}" >/dev/null
done
if grep -F -- 'model.target_module.target_action_mode=routed' "${CORE_LOG}" >/dev/null; then
  echo "[v51-eval-test:error] core preflight included routed" >&2
  exit 1
fi
if grep -F -- 'routed is locked' "${CORE_LOG}" >/dev/null; then
  echo "[v51-eval-test:error] approval-free core was treated as routed" >&2
  exit 1
fi
"${PYTHON_BIN}" - "${CORE_ROOT}/_launch/v51-core-contract/run_status.json" <<'PY'
import json
import sys
from pathlib import Path

status = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert status["run_status"] == "preflight", status
assert status["action_mode"] == "multiple", status
assert status["expected_episodes"] == 6, status
assert status["completed_episodes"] == 0, status
assert set(status["result_dirs"]) == {"off", "current", "ungated"}, status
assert status["metadata"]["utility_auc_approved"] == "false", status
PY

echo "[v51-eval-test] PASS: preflight is non-executing and residual-only"
