#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
SAM_PYTHON_BIN="${SAM_PYTHON_BIN:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
PROFILE_ROOT="${PROFILE_ROOT:-${REPO_ROOT}/artifacts/future_action_targeted_replay/v2_phase_balanced/demo_profiles_full40_replay_compatible_v3}"
MANIFEST="${MANIFEST:-${REPO_ROOT}/artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest_full320_v3.json}"


REPLAY_ROOT="${REPLAY_ROOT:-${REPO_ROOT}/artifacts/future_action_targeted_replay/v2_phase_balanced/full320_r3}"
NUM_SHARDS="${NUM_SHARDS:-8}"
LOG_ROOT="${REPLAY_ROOT}/logs"

if ((NUM_SHARDS != 8)); then
  echo "[future-action-full320:error] this launcher requires NUM_SHARDS=8" >&2
  exit 2
fi

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${REPO_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "${PROFILE_ROOT}" "${LOG_ROOT}"

run_profile_shards() {
  local -a pids=()
  local shard suite task
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    local -a tasks=()
    for suite in libero_spatial libero_object libero_goal libero_10; do
      for ((task = shard; task < 10; task += NUM_SHARDS)); do
        tasks+=("${suite}:${task}")
      done
    done
    "${PYTHON_BIN}" scripts/analysis/prepare_future_action_demo_profiles.py \
      --tasks "${tasks[@]}" \
      --output-root "${PROFILE_ROOT}" \
      --seed 42 \
      --skip-index \
      --skip-existing \
      >"${LOG_ROOT}/profiles_shard$(printf '%02d' "${shard}").log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if ((failed)); then
    echo "[future-action-full320:error] profile preparation failed; inspect ${LOG_ROOT}/profiles_shard*.log" >&2
    return 1
  fi
}

run_replay_shards() {
  local -a pids=()
  local shard
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="${shard}" "${PYTHON_BIN}" \
      scripts/analysis/run_future_action_targeted_replay.py \
      --manifest "${MANIFEST}" \
      --manifest-section full_primary \
      --allow-full-primary \
      --output-root "${REPLAY_ROOT}" \
      --max-identities 320 \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${shard}" \
      --contract-min-inputs 20 \
      --device cuda:0 \
      >"${LOG_ROOT}/replay_shard$(printf '%02d' "${shard}").log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if ((failed)); then
    echo "[future-action-full320:error] replay failed; inspect ${LOG_ROOT}/replay_shard*.log" >&2
    return 1
  fi
}

run_sam_shards() {
  local -a pids=()
  local shard
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="${shard}" "${SAM_PYTHON_BIN}" \
      scripts/analysis/segment_future_action_replay_sam3.py \
      --replay-root "${REPLAY_ROOT}" \
      --allow-full-primary \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${shard}" \
      >"${LOG_ROOT}/sam3_shard$(printf '%02d' "${shard}").log" 2>&1 &
    pids+=("$!")
  done
  local failed=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
      failed=1
    fi
  done
  if ((failed)); then
    echo "[future-action-full320:error] SAM3 failed; inspect ${LOG_ROOT}/sam3_shard*.log" >&2
    return 1
  fi
}

if [[ -f "${MANIFEST}" ]]; then
  "${PYTHON_BIN}" - "${MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
if payload.get("selection_status") != "frozen_before_model_inference":
    raise SystemExit(f"manifest is not frozen-before-inference: {path}")
if payload.get("outcome_conditioned_selection") is not False:
    raise SystemExit(f"manifest selection is outcome-conditioned: {path}")
if payload.get("trajectory_environment_contract") != "fresh_env_after_initial_state_resolution":
    raise SystemExit(f"manifest does not use the replay-compatible trajectory contract: {path}")
if len(payload.get("full_primary", [])) != 320:
    raise SystemExit(f"manifest does not contain exactly 320 identities: {path}")
print(f"[future-action-full320] reusing frozen manifest={path}")
PY
else
  echo "[future-action-full320] preparing 40 model-free demo profiles"
  run_profile_shards
  "${PYTHON_BIN}" scripts/analysis/build_future_action_phase_manifest.py \
    --profile-root "${PROFILE_ROOT}" \
    --require-full-40 \
    --output "${MANIFEST}"
fi

echo "[future-action-full320] replay_root=${REPLAY_ROOT} identities=320 arms=2 shards=${NUM_SHARDS}"
if "${PYTHON_BIN}" - "${REPLAY_ROOT}/replay_index.json" "${MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

index_path, manifest_path = map(Path, sys.argv[1:])
if not index_path.is_file():
    raise SystemExit(1)
payload = json.loads(index_path.read_text(encoding="utf-8"))
if (
    payload.get("identity_count") != 320
    or payload.get("paired_run_count") != 640
    or Path(payload.get("manifest", "")).resolve() != manifest_path.resolve()
    or payload.get("demo_manifest_translation_max_abs_error_m", 1.0) > 1.0e-3
):
    raise SystemExit(1)
print(f"[future-action-full320] reusing complete replay={index_path}")
PY
then
  :
else
  run_replay_shards
  "${PYTHON_BIN}" scripts/analysis/merge_future_action_replay_shards.py \
    --replay-root "${REPLAY_ROOT}" \
    --expected-identities 320 \
    --expected-arms 2
fi
run_sam_shards
"${PYTHON_BIN}" scripts/analysis/analyze_future_action_targeted_replay.py \
  --replay-root "${REPLAY_ROOT}" \
  --allow-full-primary
"${PYTHON_BIN}" scripts/analysis/write_future_action_full320_report.py \
  --replay-root "${REPLAY_ROOT}" \
  --manifest "${MANIFEST}"
echo "[future-action-full320] complete report=${REPO_ROOT}/docs/future_action_targeted_replay_full320.md"
