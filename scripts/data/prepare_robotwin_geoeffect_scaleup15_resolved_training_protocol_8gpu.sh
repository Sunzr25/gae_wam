#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
SIDECAR_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_sidecars_resolved_v2.json"
SIDECAR_AUDIT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2/sidecar_audit.json"
BUDGET_RECEIPT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/fixed_epoch_budget.json"
TEMPLATE="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_threeway_epoch5_v1.json"
OLD_CLEAN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long/robotwin-geoeffect-threeway-s30000-seed42-r1/step2500_scaleup15_closed_loop_v1_r1/seed_manifest"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/protocol_prep"
CLEAN_ROOT="${OUTPUT_ROOT}/clean_seed_manifest"
CLEAN_MANIFEST="${CLEAN_ROOT}/robotwin_expert_eval_seeds_v1.json"
PROTOCOL_OUTPUT="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/resolved_training_protocol.json"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)

fail() {
  echo "[resolved-protocol-prep:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "protocol preparation requires the retained eight-GPU allocation"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in "${SIDECAR_PROTOCOL}" "${SIDECAR_AUDIT}" "${BUDGET_RECEIPT}" "${TEMPLATE}"; do
  [[ -s "${path}" ]] || fail "missing resolved contract input: ${path}"
done
mkdir -p "${CLEAN_ROOT}" "${OUTPUT_ROOT}/logs"
exec {LOCK_FD}>"${OUTPUT_ROOT}/.protocol_prep.lock"
flock -n "${LOCK_FD}" || fail "another resolved protocol preparation is active"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

"${PYTHON_BIN}" - "${SIDECAR_AUDIT}" <<'PY'
import json,sys
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if d.get("status") != "PASS" or d.get("source_protocol_format") != "robotwin_geoeffect_scaleup_sidecars_resolved_v2":
    raise SystemExit("resolved sidecar audit is not PASS")
PY

DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${OUTPUT_ROOT}/logs/vulkan_runtime.json"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

PLACE_SHARD="${CLEAN_ROOT}/place_can_basket.json"
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  FIRST_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
else
  FIRST_GPU=0
fi
if ! "${PYTHON_BIN}" - "${PLACE_SHARD}" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
if not p.is_file(): raise SystemExit(1)
d=json.loads(p.read_text())
raise SystemExit(0 if d.get("format")=="robotwin_expert_eval_seed_shard_v1" and d.get("status")=="complete" and d.get("task_name")=="place_can_basket" and d.get("task_config")=="demo_clean" and len(d.get("accepted",[]))==20 else 1)
PY
then
  env -u LOCAL_RANK -u RANK -u WORLD_SIZE -u MASTER_ADDR -u MASTER_PORT \
    CUDA_VISIBLE_DEVICES="${FIRST_GPU}" \
    "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
      --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" --task-name place_can_basket \
      --task-config demo_clean --episodes 20 --candidate-start 4400000 \
      --max-candidates 1200 --instruction-seed 42 --output "${PLACE_SHARD}" \
      >"${OUTPUT_ROOT}/logs/clean_seed_select_place_can_basket.log" 2>&1
fi

merge_args=()
for task in "${TASKS[@]}"; do
  if [[ "${task}" == "place_can_basket" ]]; then
    shard="${PLACE_SHARD}"
  else
    shard="${OLD_CLEAN_ROOT}/${task}.json"
  fi
  [[ -s "${shard}" ]] || fail "missing clean seed shard: ${shard}"
  merge_args+=(--shard "${shard}" --expected-task "${task}")
done
"${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
  "${merge_args[@]}" --task-config demo_clean --episodes 20 \
  --instruction-seed 42 --output "${CLEAN_MANIFEST}" \
  >"${OUTPUT_ROOT}/logs/clean_seed_manifest_merge.log" 2>&1

"${PYTHON_BIN}" scripts/data/build_robotwin_geoeffect_scaleup15_resolved_training_protocol.py \
  --template "${TEMPLATE}" --sidecar-protocol "${SIDECAR_PROTOCOL}" \
  --sidecar-audit "${SIDECAR_AUDIT}" --fixed-epoch-budget "${BUDGET_RECEIPT}" \
  --clean-seed-manifest "${CLEAN_MANIFEST}" --output "${PROTOCOL_OUTPUT}"

echo "[resolved-protocol-prep] PASS protocol=${PROTOCOL_OUTPUT} clean_manifest=${CLEAN_MANIFEST}"
