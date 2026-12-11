#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
EPISODES=100
INSTRUCTION_SEED=42
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
OUTPUT_ROOT="${ROBOTWIN_FULL50_SEED_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/full50_eval_seeds_v1}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

fail() {
  echo "[robotwin-full50-seeds:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "seed preparation requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
mkdir -p "${OUTPUT_ROOT}/logs"
exec {LOCK_FD}>"${OUTPUT_ROOT}/.seed-prep.lock"
flock -n "${LOCK_FD}" || fail "another full-50 seed preparation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

mapfile -t TASKS < <("${PYTHON_BIN}" - <<'PY'
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
print("\n".join(OFFICIAL_TASK_NAMES))
PY
)
(( ${#TASKS[@]} == 50 )) || fail "official task list does not contain 50 tasks"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} == 8 )) || fail "expected eight visible GPU identifiers"

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${RUNTIME_DIR}/manifest.json" ]]; then
  export LD_LIBRARY_PATH="${RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${RUNTIME_DIR}/lib/libvulkan.so.1"
fi

shard_complete() {
  local path="$1"
  local task="$2"
  local config="$3"
  "${PYTHON_BIN}" - "${path}" "${task}" "${config}" <<'PY'
import json, sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.load(open(p))
ok=(d.get("format")=="robotwin_expert_eval_seed_shard_v1"
    and d.get("status")=="complete"
    and d.get("task_name")==sys.argv[2]
    and d.get("task_config")==sys.argv[3]
    and d.get("episodes_per_task")==100
    and len(d.get("accepted",[]))==100)
raise SystemExit(0 if ok else 1)
PY
}

run_phase() {
  local phase="$1"
  local task_config candidate_start
  case "${phase}" in
    clean) task_config=demo_clean; candidate_start=6100000 ;;
    random) task_config=demo_randomized; candidate_start=7100000 ;;
    *) fail "unexpected phase ${phase}" ;;
  esac
  local phase_root="${OUTPUT_ROOT}/${phase}"
  local shard_root="${phase_root}/shards"
  local manifest="${phase_root}/robotwin_expert_eval_seeds_v1.json"
  mkdir -p "${shard_root}"

  for ((batch_start=0; batch_start<50; batch_start+=8)); do
    local -a pids=()
    local -a launched=()
    local offset position task shard log
    for ((offset=0; offset<8 && batch_start+offset<50; offset+=1)); do
      position=$((batch_start + offset))
      task="${TASKS[position]}"
      shard="${shard_root}/${task}.json"
      log="${OUTPUT_ROOT}/logs/${phase}_${task}.log"
      if shard_complete "${shard}" "${task}" "${task_config}"; then
        echo "[robotwin-full50-seeds] reuse phase=${phase} task=${task}"
        continue
      fi
      env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        CUDA_VISIBLE_DEVICES="${GPU_IDS[offset]}" \
        "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
          --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" --task-name "${task}" \
          --task-config "${task_config}" --episodes "${EPISODES}" \
          --candidate-start "${candidate_start}" --max-candidates 5000 \
          --instruction-seed "${INSTRUCTION_SEED}" --output "${shard}" \
          >"${log}" 2>&1 &
      pids+=("$!")
      launched+=("${task}")
    done
    local failed=0 index
    for index in "${!pids[@]}"; do
      if ! wait "${pids[index]}"; then
        failed=1
        echo "[robotwin-full50-seeds:error] phase=${phase} task=${launched[index]} failed" >&2
        tail -n 100 "${OUTPUT_ROOT}/logs/${phase}_${launched[index]}.log" >&2 || true
      fi
    done
    (( failed == 0 )) || fail "one or more ${phase} seed selectors failed"
  done

  local -a merge_args=()
  local task shard
  for task in "${TASKS[@]}"; do
    shard="${shard_root}/${task}.json"
    shard_complete "${shard}" "${task}" "${task_config}" \
      || fail "invalid completed shard phase=${phase} task=${task}"
    merge_args+=(--shard "${shard}" --expected-task "${task}")
  done
  "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
    "${merge_args[@]}" --task-config "${task_config}" --episodes "${EPISODES}" \
    --instruction-seed "${INSTRUCTION_SEED}" --output "${manifest}" \
    >"${OUTPUT_ROOT}/logs/${phase}_merge.log"
  echo "[robotwin-full50-seeds] phase=${phase} frozen=${manifest}"
}

run_phase clean
run_phase random
echo "[robotwin-full50-seeds:done] root=${OUTPUT_ROOT}"
