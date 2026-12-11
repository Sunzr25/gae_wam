#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${GEOEFFECT_SCALEUP_ACTION:-pilot}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
PROTOCOL="${GEOEFFECT_SCALEUP_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup_v1.json}"
PILOT_MASK_ROOT="${GEOEFFECT_SCALEUP_PILOT_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_pilot_v1}"
EXISTING_AUDIT="${GEOEFFECT_EXISTING_SIDECAR_AUDIT:-${REPO_ROOT}/artifacts/robotwin_geoproof/teacher_prep_v1/sidecar_audit.json}"
AUDIT_ROOT="${GEOEFFECT_SCALEUP_AUDIT_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_compatibility_v1}"
RECEIPT_ROOT="${AUDIT_ROOT}/receipts"
MIN_FREE_GIB="${MIN_FREE_GIB:-80}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
ROBOTWIN_HF_HOME="${ROBOTWIN_HF_HOME:-${DATA_ROOT}/.cache/huggingface}"

NEW_TASK_INDICES=(3 6 11 19 26 28 35 37 44 46)
NEW_TASK_NAMES=(
  blocks_ranking_size
  dump_bin_bigbin
  lift_pot
  pick_dual_bottles
  place_cans_plasticbox
  place_dual_shoes
  place_phone_stand
  press_stapler
  stack_blocks_three
  stack_bowls_three
)

fail() {
  echo "[robotwin-geoeffect-scaleup:error] $*" >&2
  exit 2
}

case "${ACTION}" in
  inventory|preflight|pilot|audit) ;;
  *) fail "GEOEFFECT_SCALEUP_ACTION must be inventory, preflight, pilot, or audit" ;;
esac
[[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || fail "NUM_GPUS must be positive"
(( NUM_GPUS >= 8 )) || fail "The preregistered pilot requires at least 8 GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -f "${PROTOCOL}" ]] || fail "Missing protocol: ${PROTOCOL}"
[[ -d "${DATASET_ROOT}" ]] || fail "Missing unified dataset: ${DATASET_ROOT}"
[[ -f "${EXISTING_AUDIT}" ]] || fail "Missing five-task sidecar audit: ${EXISTING_AUDIT}"
command -v flock >/dev/null 2>&1 || fail "flock is required"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=()
  for ((index=0; index<NUM_GPUS; index++)); do GPU_IDS+=("${index}"); done
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "Fewer than 8 visible GPUs"

mkdir -p "${AUDIT_ROOT}/logs" "${RECEIPT_ROOT}" "${PILOT_MASK_ROOT}"
mkdir -p "${ROBOTWIN_HF_HOME}"
exec {LOCK_FD}>"${AUDIT_ROOT}/.compatibility.lock"
flock -n "${LOCK_FD}" || fail "another compatibility run owns ${AUDIT_ROOT}/.compatibility.lock"

AVAILABLE_KIB="$(df -Pk "${PREP_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
(( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HOME="${ROBOTWIN_HF_HOME}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
cd "${REPO_ROOT}"

audit_args=(
  --protocol "${PROTOCOL}"
  --dataset-root "${DATASET_ROOT}"
  --archive-root "${ARCHIVE_ROOT}"
  --robotwin-root "${ROBOTWIN_VENDOR_ROOT}"
  --pilot-mask-root "${PILOT_MASK_ROOT}"
  --existing-sidecar-audit "${EXISTING_AUDIT}"
  --receipt-root "${RECEIPT_ROOT}"
)

if [[ "${ACTION}" == "inventory" ]]; then
  "${PYTHON_BIN}" scripts/data/audit_robotwin_geoeffect_scaleup_readiness.py \
    --mode inventory "${audit_args[@]}" \
    --output "${AUDIT_ROOT}/inventory.json"
  exit 0
fi

# Use the same driver-matched NVIDIA userspace bundle as the already validated
# five-task collector.  The scheduler image otherwise exposes a different
# Vulkan loader than the interactive development environment.
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${AUDIT_ROOT}/logs/vulkan_runtime.json"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${AUDIT_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  [[ -e "${FFMPEG_SHIM_DIR}/ffmpeg" ]] \
    || ln -s "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  "${PYTHON_BIN}" - <<'PY'
import importlib.util
required = ("h5py", "huggingface_hub", "numpy", "pandas", "sapien")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit("missing compatibility modules: " + ", ".join(missing))
PY

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
    --require collection \
    --robotwin-python "${PYTHON_BIN}" \
    --output-json "${AUDIT_ROOT}/collection_preflight.json" \
    >"${AUDIT_ROOT}/logs/collection_preflight.log"

if [[ "${ACTION}" == "preflight" ]]; then
  echo "[robotwin-geoeffect-scaleup] environment preflight PASS"
  exit 0
fi

if [[ "${ACTION}" == "audit" ]]; then
  "${PYTHON_BIN}" scripts/data/audit_robotwin_geoeffect_scaleup_readiness.py \
    --mode compatibility --hash-archives "${audit_args[@]}" \
    --output "${AUDIT_ROOT}/compatibility_report.json"
  exit 0
fi

missing_archives="$(${PYTHON_BIN} - "${ARCHIVE_ROOT}" "${NEW_TASK_INDICES[@]}" <<'PY'
import sys
from pathlib import Path

from scripts.geometry.export_robotwin2_official_raw import (
    OFFICIAL_TASK_NAMES,
    _resolve_local_archive,
)

archive_root = Path(sys.argv[1])
missing = []
for raw_index in sys.argv[2:]:
    task_index = int(raw_index)
    task_name = OFFICIAL_TASK_NAMES[task_index]
    archive = _resolve_local_archive(
        archive_root, task=task_name, variant="clean", count=50
    )
    if not archive.is_file():
        missing.append(task_name)
print(" ".join(missing))
PY
)"
if [[ -n "${missing_archives}" ]]; then
  fail "missing official clean archives: ${missing_archives}. Hydrate them on a network-capable host with scripts/data/download_robotwin_geoeffect_scaleup_archives.sh; scheduler jobs never download data"
fi

echo "[robotwin-geoeffect-scaleup] prepare exact replay inputs from prehydrated archives"
preparation_failed=0
for position in "${!NEW_TASK_INDICES[@]}"; do
  task_index="${NEW_TASK_INDICES[position]}"
  task_name="${NEW_TASK_NAMES[position]}"
  receipt="${RECEIPT_ROOT}/${task_name}.json"
  log="${AUDIT_ROOT}/logs/prepare_${task_name}.log"
  replay_manifest="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask_pilot/native_replay_manifest.json"
  if [[ -f "${replay_manifest}" ]] && "${PYTHON_BIN}" - "${replay_manifest}" "${task_name}" <<'PY'
import json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
required = {
    "format": "robotwin_native_target_replay_v1",
    "task_name": sys.argv[2],
    "task_config": "demo_clean_target_mask_pilot",
    "num_seeds": 50,
    "num_trajectories": 50,
}
for key, expected in required.items():
    if manifest.get(key) != expected:
        raise SystemExit(f"replay manifest mismatch for {key}: {manifest.get(key)!r} != {expected!r}")
source = Path(manifest["source_archive"])
if not source.is_file() or source.stat().st_size != int(manifest["source_archive_size"]):
    raise SystemExit("replay source archive is missing or changed size")
PY
  then
    echo "[robotwin-geoeffect-scaleup] reuse replay inputs ${task_name}" >"${log}"
    "${PYTHON_BIN}" - "${receipt}" "${task_index}" "${task_name}" <<'PY'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
payload = {"stage": "prepare_reused", "status": "PASS", "task_index": int(sys.argv[2]), "task_name": sys.argv[3]}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
  elif (
    "${PYTHON_BIN}" scripts/mask/prepare_robotwin2_native_replay.py \
      --archive-root "${ARCHIVE_ROOT}" \
      --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
      --task-config demo_clean_target_mask_pilot \
      --task-index "${task_index}"
  ) >"${log}" 2>&1; then
    "${PYTHON_BIN}" - "${receipt}" "${task_index}" "${task_name}" <<'PY'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
payload = {"stage": "prepare", "status": "PASS", "task_index": int(sys.argv[2]), "task_name": sys.argv[3]}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
  else
    preparation_failed=1
    "${PYTHON_BIN}" - "${receipt}" "${task_index}" "${task_name}" "${log}" <<'PY'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
payload = {"stage": "prepare", "status": "FAIL", "task_index": int(sys.argv[2]), "task_name": sys.argv[3], "log": sys.argv[4]}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
  fi
done

echo "[robotwin-geoeffect-scaleup] collect one exact-replay episode per new task"
collection_failed=0
for batch_start in 0 8; do
  pids=()
  positions=()
  batch_stop=$((batch_start + 8))
  (( batch_stop > ${#NEW_TASK_INDICES[@]} )) && batch_stop=${#NEW_TASK_INDICES[@]}
  for ((position=batch_start; position<batch_stop; position++)); do
    task_index="${NEW_TASK_INDICES[position]}"
    task_name="${NEW_TASK_NAMES[position]}"
    receipt="${RECEIPT_ROOT}/${task_name}.json"
    if ! "${PYTHON_BIN}" - "${receipt}" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
raise SystemExit(0 if path.is_file() and json.loads(path.read_text())["status"] == "PASS" else 1)
PY
    then
      collection_failed=1
      continue
    fi
    mask_manifest="${PILOT_MASK_ROOT}/${task_name}/manifest.json"
    if [[ -f "${mask_manifest}" ]] && \
       "${PYTHON_BIN}" - "${mask_manifest}" <<'PY'
import json, sys
from pathlib import Path
raise SystemExit(0 if json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("status") == "complete" else 1)
PY
    then
      echo "[robotwin-geoeffect-scaleup] reuse completed pilot ${task_name}"
      continue
    fi
    log="${AUDIT_ROOT}/logs/collect_${task_name}.log"
    (
      set +e
      env \
        -u LOCAL_RANK -u RANK -u WORLD_SIZE \
        ROBOTWIN_PYTHON="${PYTHON_BIN}" \
        EXPORT_PYTHON="${PYTHON_BIN}" \
        NATIVE_MASK_PILOT=true \
        NATIVE_MASK_STORE="${PILOT_MASK_ROOT}/${task_name}" \
        ROBOTWIN_NATIVE_LOG_ROOT="${AUDIT_ROOT}/native_logs" \
        TASK_INDEX="${task_index}" \
        GPU_ID="${GPU_IDS[position-batch_start]}" \
        bash scripts/mask/run_robotwin2_native_mask_task.sh \
        >"${log}" 2>&1
      exit_code=$?
      "${PYTHON_BIN}" - "${RECEIPT_ROOT}/${task_name}.json" "${task_index}" "${task_name}" "${log}" "${exit_code}" <<'PY'
import json, os, sys
from pathlib import Path
path = Path(sys.argv[1])
code = int(sys.argv[5])
payload = {"stage": "collect_export", "status": "PASS" if code == 0 else "FAIL", "task_index": int(sys.argv[2]), "task_name": sys.argv[3], "log": sys.argv[4], "exit_code": code}
temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
      exit "${exit_code}"
    ) &
    pids+=("$!")
    positions+=("${position}")
  done
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then collection_failed=1; fi
  done
done

set +e
"${PYTHON_BIN}" scripts/data/audit_robotwin_geoeffect_scaleup_readiness.py \
  --mode compatibility --hash-archives "${audit_args[@]}" \
  --output "${AUDIT_ROOT}/compatibility_report.json" \
  2>&1 | tee "${AUDIT_ROOT}/logs/compatibility_audit.log"
audit_exit=${PIPESTATUS[0]}
set -e

if (( preparation_failed != 0 || collection_failed != 0 || audit_exit != 0 )); then
  fail "compatibility pilot recorded one or more failures; inspect ${AUDIT_ROOT}/compatibility_report.json"
fi
echo "[robotwin-geoeffect-scaleup:done] ${AUDIT_ROOT}/compatibility_report.json"
