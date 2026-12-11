#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
SAM_PYTHON_BIN="${SAM_PYTHON_BIN:-/data/user/mask3dimagewam/envs/sam3/bin/python}"
REPLAY_ROOT="${REPLAY_ROOT:-${REPO_ROOT}/artifacts/future_action_targeted_replay/v2_phase_balanced/smoke}"
MANIFEST="${MANIFEST:-${REPO_ROOT}/artifacts/future_action_targeted_replay/v2_phase_balanced/sampling_manifest.json}"
NUM_SHARDS="${NUM_SHARDS:-8}"
LOG_ROOT="${REPLAY_ROOT}/logs"

export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}:${REPO_ROOT}/experiments/libero${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p "${LOG_ROOT}"

run_replay_shards() {
  local -a pids=()
  local shard
  for ((shard = 0; shard < NUM_SHARDS; shard++)); do
    CUDA_VISIBLE_DEVICES="${shard}" "${PYTHON_BIN}" \
      scripts/analysis/run_future_action_targeted_replay.py \
      --manifest "${MANIFEST}" \
      --output-root "${REPLAY_ROOT}" \
      --max-identities 32 \
      --num-shards "${NUM_SHARDS}" \
      --shard-index "${shard}" \
      --contract-min-inputs 1 \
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
    echo "[future-action-phase-smoke:error] at least one replay shard failed; inspect ${LOG_ROOT}" >&2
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
    echo "[future-action-phase-smoke:error] at least one SAM3 shard failed; inspect ${LOG_ROOT}" >&2
    return 1
  fi
}

echo "[future-action-phase-smoke] replay_root=${REPLAY_ROOT} identities=32 arms=2 shards=${NUM_SHARDS}"
run_replay_shards
"${PYTHON_BIN}" scripts/analysis/merge_future_action_replay_shards.py \
  --replay-root "${REPLAY_ROOT}" \
  --expected-identities 32 \
  --expected-arms 2
run_sam_shards
"${PYTHON_BIN}" scripts/analysis/analyze_future_action_targeted_replay.py \
  --replay-root "${REPLAY_ROOT}"
"${PYTHON_BIN}" scripts/analysis/write_future_action_phase_smoke_report.py \
  --replay-root "${REPLAY_ROOT}" \
  --manifest "${MANIFEST}"
echo "[future-action-phase-smoke] complete; full-320 was not generated or executed"
