#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[random-seed-repair:error] NUM_GPUS must be 8" >&2
  exit 2
}

RUN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
CANONICAL_ROOT="${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_v1"
CANONICAL_MANIFEST="${CANONICAL_ROOT}/robotwin_expert_eval_seeds_v1.json"
REPAIR_ROOT="${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_repair_v2"
REPAIRED_MANIFEST="${REPAIR_ROOT}/robotwin_expert_eval_seeds_v2.json"
EVAL_ROOT="${RUN_ROOT}/closed_loop_eval_v1"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_scaleup15_resolved_v2_robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
EPISODES=20
CANDIDATE_START=5900000
MAX_CANDIDATES=1200
SEED=42

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)

fail() {
  echo "[random-seed-repair:error] $*" >&2
  exit 2
}

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${ROBOTWIN_VENDOR_ROOT}" ]] || fail "RoboTwin checkout is missing"
[[ -s "${CANONICAL_MANIFEST}" ]] || fail "original frozen manifest is missing"
mkdir -p "${REPAIR_ROOT}/logs" "${EVAL_ROOT}/logs" "${RUN_ROOT}/failed_attempts/random_seed_replay_failure_5800004"
exec {LOCK_FD}>"${RUN_ROOT}/.random-seed-repair-v2.lock"
flock -n "${LOCK_FD}" || fail "another random seed repair is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

manifest_is_complete() {
  local manifest="$1"
  "${PYTHON_BIN}" - "${manifest}" <<'PY'
import json
import sys
from pathlib import Path

value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert value["format"] == "robotwin_expert_eval_seed_manifest_v1"
assert value["status"] == "frozen"
assert value["task_config"] == "demo_randomized"
assert value["episodes_per_task"] == 20
assert value["instruction_seed"] == 42
assert value["selection_reads_policy_outputs"] is False
assert len(value["task_order"]) == 15
for task in value["task_order"]:
    rows = value["tasks"][task]["accepted"]
    assert len(rows) == 20
    assert len({int(row["seed"]) for row in rows}) == 20
PY
}

if ! manifest_is_complete "${REPAIRED_MANIFEST}" 2>/dev/null; then
  echo "[random-seed-repair] selecting a fresh policy-independent Random manifest"
  for ((batch_start=0; batch_start<${#TASKS[@]}; batch_start+=8)); do
    pids=()
    launched=()
    for ((offset=0; offset<8 && batch_start+offset<${#TASKS[@]}; offset+=1)); do
      position=$((batch_start + offset))
      task="${TASKS[position]}"
      shard="${REPAIR_ROOT}/${task}.json"
      log="${REPAIR_ROOT}/logs/select_${task}.log"
      if [[ -s "${shard}" ]]; then
        continue
      fi
      env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
        CUDA_VISIBLE_DEVICES="${GPU_IDS[offset]}" \
        "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
          --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
          --task-name "${task}" --task-config demo_randomized \
          --episodes "${EPISODES}" --candidate-start "${CANDIDATE_START}" \
          --max-candidates "${MAX_CANDIDATES}" --instruction-seed "${SEED}" \
          --output "${shard}" >"${log}" 2>&1 &
      pids+=("$!")
      launched+=("${task}")
    done
    failed=0
    for index in "${!pids[@]}"; do
      if ! wait "${pids[index]}"; then
        failed=1
        task="${launched[index]}"
        tail -n 120 "${REPAIR_ROOT}/logs/select_${task}.log" >&2 || true
      fi
    done
    (( failed == 0 )) || fail "one or more expert seed selectors failed"
  done

  merge_args=()
  for task in "${TASKS[@]}"; do
    [[ -s "${REPAIR_ROOT}/${task}.json" ]] || fail "missing seed shard: ${task}"
    merge_args+=(--shard "${REPAIR_ROOT}/${task}.json" --expected-task "${task}")
  done
  "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
    "${merge_args[@]}" --task-config demo_randomized \
    --episodes "${EPISODES}" --instruction-seed "${SEED}" \
    --output "${REPAIRED_MANIFEST}" >"${REPAIR_ROOT}/logs/merge.log" 2>&1
fi
manifest_is_complete "${REPAIRED_MANIFEST}" || fail "repaired manifest failed validation"

if [[ ! -s "${REPAIR_ROOT}/original_manifest_replay_failure.json" ]]; then
  cp -p "${CANONICAL_MANIFEST}" "${REPAIR_ROOT}/original_manifest_replay_failure.json"
fi
"${PYTHON_BIN}" - "${REPAIR_ROOT}/failure_receipt.json" "${CANONICAL_MANIFEST}" <<'PY'
import datetime as dt
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    path.write_text(json.dumps({
        "format": "robotwin_random_seed_replay_failure_v1",
        "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "failed_task": "dump_bin_bigbin",
        "failed_seed": 5800004,
        "failure_stage": "scene_setup_before_policy_action",
        "failure_category": "unstable_scene",
        "affected_arms": ["imagewam", "geoeffect_imagewam"],
        "original_manifest": str(Path(sys.argv[2]).resolve()),
        "repair_policy": "fresh_policy_independent_official_expert_manifest",
        "policy_outputs_read_for_repair": False,
    }, indent=2) + "\n", encoding="utf-8")
PY

cp -p "${REPAIRED_MANIFEST}" "${CANONICAL_MANIFEST}.repair-v2.tmp"
mv "${CANONICAL_MANIFEST}.repair-v2.tmp" "${CANONICAL_MANIFEST}"

archive_partial_eval() {
  local arm="$1"
  local source="${RESULT_ROOT}/closed_loop_${arm}_random_epoch5_v1"
  [[ -e "${source}" ]] || return 0
  local destination="${RUN_ROOT}/failed_attempts/random_seed_replay_failure_5800004/$(basename "${source}")"
  if [[ -e "${destination}" ]]; then
    destination="${destination}__$(date -u +%Y%m%dT%H%M%SZ)"
  fi
  mv "${source}" "${destination}"
  echo "[random-seed-repair] preserved partial evaluation ${source} -> ${destination}"
}
archive_partial_eval imagewam
archive_partial_eval geoeffect_imagewam

echo "[random-seed-repair] replaying 300 exact repaired Random episodes per arm"
ROBOTWIN_DUAL_EVAL_PHASES=random \
ROBOTWIN_DUAL_RANDOM_SEED_MANIFEST="${CANONICAL_MANIFEST}" \
NUM_GPUS=8 \
  bash scripts/flux2/run_eval_robotwin_geoeffect_scaleup15_epoch5_dual_8gpu.sh

"${PYTHON_BIN}" scripts/analysis/summarize_robotwin_dual_eval_detailed.py \
  --image-clean "${RESULT_ROOT}/closed_loop_imagewam_clean_epoch5_v1/summary.json" \
  --geoeffect-clean "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_clean_epoch5_v1/summary.json" \
  --image-random "${RESULT_ROOT}/closed_loop_imagewam_random_epoch5_v1/summary.json" \
  --geoeffect-random "${RESULT_ROOT}/closed_loop_geoeffect_imagewam_random_epoch5_v1/summary.json" \
  --output-json "${RUN_ROOT}/imagewam_vs_geoeffect_clean_random_detailed.json" \
  --output-md "${RUN_ROOT}/imagewam_vs_geoeffect_clean_random_detailed.md"

echo "[random-seed-repair:done] manifest=${CANONICAL_MANIFEST}"
