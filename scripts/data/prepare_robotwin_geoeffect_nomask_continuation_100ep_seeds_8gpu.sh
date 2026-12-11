#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[nomask-100ep-seeds:error] exactly eight GPUs are required" >&2
  exit 2
}

RUN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
CLEAN_SEED_ROOT="${RUN_ROOT}/frozen_seed_manifests_100ep_v1"
RANDOM_SEED_ROOT="${RUN_ROOT}/frozen_seed_manifests_100ep_v2"
ROBOTWIN_VENDOR_ROOT="${REPO_ROOT}/third_party/RoboTwin"
VULKAN_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
WARP_CACHE_ROOT="${ROBOTWIN_SEED_WARP_CACHE_ROOT:-/tmp/imagewam-warp-cache-seed-manifest-v2}"
EPISODES=100
INSTRUCTION_SEED=42

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)

fail() {
  echo "[nomask-100ep-seeds:error] $*" >&2
  exit 2
}

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${ROBOTWIN_VENDOR_ROOT}" ]] || fail "RoboTwin checkout is missing: ${ROBOTWIN_VENDOR_ROOT}"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"

mkdir -p "${CLEAN_SEED_ROOT}/logs" "${RANDOM_SEED_ROOT}/logs" "${WARP_CACHE_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.nomask-100ep-seed-prep.lock"
flock -n "${LOCK_FD}" || fail "another 100-episode seed preparation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_DIR="${VULKAN_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_DIR}/manifest.json" ]]; then
  export LD_LIBRARY_PATH="${VULKAN_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_DIR}/lib/libvulkan.so.1"
fi

shard_complete() {
  local path="$1"
  local task="$2"
  local task_config="$3"
  local setup_replay_checks="$4"
  "${PYTHON_BIN}" - "${path}" "${task}" "${task_config}" "${setup_replay_checks}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
value = json.loads(path.read_text(encoding="utf-8"))
accepted = value.get("accepted", [])
valid = (
    value.get("format") == "robotwin_expert_eval_seed_shard_v1"
    and value.get("status") == "complete"
    and value.get("task_name") == sys.argv[2]
    and value.get("task_config") == sys.argv[3]
    and int(value.get("setup_replay_checks", 0)) == int(sys.argv[4])
    and value.get("episodes_per_task") == 100
    and len(accepted) == 100
    and len({int(row["seed"]) for row in accepted}) == 100
)
raise SystemExit(0 if valid else 1)
PY
}

manifest_complete() {
  local path="$1"
  local task_config="$2"
  local setup_replay_checks="$3"
  "${PYTHON_BIN}" - "${path}" "${task_config}" "${setup_replay_checks}" "${TASKS[@]}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
value = json.loads(path.read_text(encoding="utf-8"))
tasks = sys.argv[4:]
valid = (
    value.get("format") == "robotwin_expert_eval_seed_manifest_v1"
    and value.get("status") == "frozen"
    and value.get("task_config") == sys.argv[2]
    and int(value.get("setup_replay_checks", 0)) == int(sys.argv[3])
    and value.get("episodes_per_task") == 100
    and value.get("task_order") == tasks
    and set(value.get("tasks", {})) == set(tasks)
    and all(len(value["tasks"][task].get("accepted", [])) == 100 for task in tasks)
)
raise SystemExit(0 if valid else 1)
PY
}

run_phase() {
  local phase="$1"
  local task_config candidate_start seed_root setup_replay_checks
  case "${phase}" in
    clean)
      task_config=demo_clean
      candidate_start=6100000
      seed_root="${CLEAN_SEED_ROOT}"
      setup_replay_checks=0
      ;;
    random)
      task_config=demo_randomized
      candidate_start=7100000
      seed_root="${RANDOM_SEED_ROOT}"
      setup_replay_checks=2
      ;;
    *) fail "unexpected phase: ${phase}" ;;
  esac

  local phase_root="${seed_root}/${phase}"
  local shard_root="${phase_root}/shards"
  local manifest="${phase_root}/robotwin_expert_eval_seeds_v1.json"
  local log_root="${seed_root}/logs"
  mkdir -p "${shard_root}" "${log_root}"

  if manifest_complete "${manifest}" "${task_config}" "${setup_replay_checks}"; then
    echo "[nomask-100ep-seeds] reuse frozen phase=${phase} manifest=${manifest}"
    return 0
  fi

  local batch_start offset position task shard log warp_cache
  for ((batch_start=0; batch_start<${#TASKS[@]}; batch_start+=8)); do
    local -a pids=()
    local -a launched=()
    for ((offset=0; offset<8 && batch_start+offset<${#TASKS[@]}; offset+=1)); do
      position=$((batch_start + offset))
      task="${TASKS[position]}"
      shard="${shard_root}/${task}.json"
      log="${log_root}/${phase}_${task}.log"
      if shard_complete "${shard}" "${task}" "${task_config}" "${setup_replay_checks}"; then
        echo "[nomask-100ep-seeds] reuse phase=${phase} task=${task}"
        continue
      fi
      # Warp's NVRTC compiler creates and removes .pch files in its cache.  The
      # selectors run concurrently, so sharing the default ~/.cache/warp path
      # lets one process delete another process's file and leaves RoboTwin with
      # a half-initialized Robot (no left_planner/right_planner).  Keep one
      # cache per GPU; batches are serialized, so it is safe and useful to reuse
      # that GPU-local cache for the next task.
      warp_cache="${WARP_CACHE_ROOT}/${phase}/gpu-${GPU_IDS[offset]}"
      mkdir -p "${warp_cache}"
      env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        CUDA_VISIBLE_DEVICES="${GPU_IDS[offset]}" \
        WARP_CACHE_PATH="${warp_cache}" \
        "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
          --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
          --task-name "${task}" --task-config "${task_config}" \
          --episodes "${EPISODES}" --candidate-start "${candidate_start}" \
          --max-candidates 5000 --instruction-seed "${INSTRUCTION_SEED}" \
          --setup-replay-checks "${setup_replay_checks}" \
          --output "${shard}" >"${log}" 2>&1 &
      pids+=("$!")
      launched+=("${task}")
    done

    local failed=0 index
    for index in "${!pids[@]}"; do
      if ! wait "${pids[index]}"; then
        failed=1
        echo "[nomask-100ep-seeds:error] phase=${phase} task=${launched[index]} failed" >&2
        tail -n 100 "${log_root}/${phase}_${launched[index]}.log" >&2 || true
      fi
    done
    (( failed == 0 )) || fail "one or more ${phase} seed selectors failed"
  done

  local -a merge_args=()
  for task in "${TASKS[@]}"; do
    shard="${shard_root}/${task}.json"
    shard_complete "${shard}" "${task}" "${task_config}" "${setup_replay_checks}" \
      || fail "invalid seed shard phase=${phase} task=${task}"
    merge_args+=(--shard "${shard}" --expected-task "${task}")
  done
  "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
    "${merge_args[@]}" --task-config "${task_config}" \
    --episodes "${EPISODES}" --instruction-seed "${INSTRUCTION_SEED}" \
    --setup-replay-checks "${setup_replay_checks}" \
    --output "${manifest}" >"${log_root}/${phase}_merge.log" 2>&1
  manifest_complete "${manifest}" "${task_config}" "${setup_replay_checks}" \
    || fail "merged ${phase} manifest is incomplete"
  echo "[nomask-100ep-seeds] phase=${phase} frozen=${manifest}"
}

run_phase clean
run_phase random
echo "[nomask-100ep-seeds:done] clean_root=${CLEAN_SEED_ROOT} random_root=${RANDOM_SEED_ROOT}"
