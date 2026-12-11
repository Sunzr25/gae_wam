#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${GEOEFFECT_SCALEUP_SIDECAR_ACTION:-collect}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
PROTOCOL="${GEOEFFECT_SCALEUP_SIDECAR_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_sidecars_v1.json}"
COMPATIBILITY_REPORT="${GEOEFFECT_SCALEUP_COMPATIBILITY_REPORT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_compatibility_v1/compatibility_report.json}"
FALLBACK_PILOT_REPORT="${GEOEFFECT_SCALEUP_FALLBACK_PILOT_REPORT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/fallback_pilot_report.json}"
MASK_ROOT="${GEOEFFECT_SCALEUP_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_clean_v1}"
GEOMETRY_ROOT="${GEOEFFECT_SCALEUP_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_clean_v1}"
AUDIT_ROOT="${GEOEFFECT_SCALEUP_SIDECAR_AUDIT_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_v1}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
MIN_FREE_GIB="${MIN_FREE_GIB:-200}"

fail() {
  echo "[robotwin-geoeffect-sidecars:error] $*" >&2
  exit 2
}

case "${ACTION}" in preflight|collect|audit) ;; *) fail "action must be preflight, collect, or audit" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the full sidecar pipeline requires exactly eight GPUs"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in "${PROTOCOL}" "${DATASET_ROOT}/meta/info.json"; do
  [[ -s "${path}" ]] || fail "missing sidecar input: ${path}"
done
command -v flock >/dev/null 2>&1 || fail "flock is required"

mkdir -p "${AUDIT_ROOT}/logs" "${AUDIT_ROOT}/receipts"
exec {LOCK_FD}>"${AUDIT_ROOT}/.sidecars.lock"
flock -n "${LOCK_FD}" || fail "another full sidecar pipeline owns ${AUDIT_ROOT}/.sidecars.lock"

AVAILABLE_KIB="$(df -Pk "${PREP_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk free space"
(( AVAILABLE_KIB >= MIN_FREE_GIB * 1024 * 1024 )) \
  || fail "need ${MIN_FREE_GIB} GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
cd "${REPO_ROOT}"

mapfile -t TASK_ROWS < <("${PYTHON_BIN}" - "${PROTOCOL}" <<'PY'
import json, sys
from pathlib import Path
protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
formats = {
    "robotwin_geoeffect_scaleup_sidecars_v1": "preregistered_before_full_sidecar_collection",
    "robotwin_geoeffect_scaleup_sidecars_resolved_v2": "resolved_after_preregistered_fallback_pilot_pass_before_full_collection",
}
if protocol.get("format") not in formats:
    raise SystemExit("unexpected sidecar protocol format")
if protocol.get("status") != formats[protocol["format"]]:
    raise SystemExit("sidecar protocol status does not match its format")
dataset = protocol["dataset"]
indices = [int(v) for v in dataset["task_indices"]]
names = [str(v) for v in dataset["task_names"]]
if len(indices) != 15 or len(names) != 15 or len(set(indices)) != 15:
    raise SystemExit("sidecar protocol must contain 15 unique aligned tasks")
from scripts.geometry.export_robotwin2_official_raw import OFFICIAL_TASK_NAMES
if names != [OFFICIAL_TASK_NAMES[index] for index in indices]:
    raise SystemExit("sidecar protocol task indices/names disagree with official order")
for index, name in zip(indices, names, strict=True):
    print(f"{index}\t{name}")
PY
)
(( ${#TASK_ROWS[@]} == 15 )) || fail "protocol did not resolve 15 task rows"
TASK_INDICES=()
TASK_NAMES=()
NEW_TASK_INDICES=()
NEW_TASK_NAMES=()
for row in "${TASK_ROWS[@]}"; do
  IFS=$'\t' read -r task_index task_name <<<"${row}"
  TASK_INDICES+=("${task_index}")
  TASK_NAMES+=("${task_name}")
  case "${task_index}" in
    0|1|8|17|41) ;;
    *) NEW_TASK_INDICES+=("${task_index}"); NEW_TASK_NAMES+=("${task_name}") ;;
  esac
done
(( ${#NEW_TASK_INDICES[@]} == 10 )) || fail "expected ten tasks beyond the validated existing five"

if [[ "${ACTION}" != "preflight" ]]; then
  [[ -s "${COMPATIBILITY_REPORT}" ]] \
    || fail "compatibility must finish first: ${COMPATIBILITY_REPORT}"
  "${PYTHON_BIN}" - "${PROTOCOL}" "${COMPATIBILITY_REPORT}" "${FALLBACK_PILOT_REPORT}" <<'PY'
import hashlib, json, sys
from pathlib import Path
protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
report = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
if report.get("format") != "robotwin_geoeffect_scaleup_readiness_v1" or report.get("status") != "PASS":
    raise SystemExit("compatibility report is not PASS")
expected = list(zip(protocol["dataset"]["task_indices"], protocol["dataset"]["task_names"]))
actual = [(row.get("task_index"), row.get("task_name")) for row in report.get("tasks", [])]

def digest(path):
    current = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            current.update(chunk)
    return current.hexdigest()

def verify_binding(binding):
    path = Path(binding["path"])
    if not path.is_file() or path.stat().st_size != int(binding["size_bytes"]):
        raise SystemExit(f"bound file missing or changed size: {path}")
    if digest(path) != binding["sha256"]:
        raise SystemExit(f"bound file changed SHA-256: {path}")
    return path

def verify_archive(row):
    expected_digest = row.get("archive", {}).get("sha256", "")
    if len(expected_digest) != 64:
        raise SystemExit(f"archive is not hash-bound: {row.get('task_name')}")
    archive = Path(row["archive"]["path"])
    if not archive.is_file() or digest(archive) != expected_digest:
        raise SystemExit(f"hash-bound archive disappeared or changed: {archive}")

if protocol.get("format") == "robotwin_geoeffect_scaleup_sidecars_v1":
    if actual != expected or any(row.get("status") != "PASS" for row in report["tasks"]):
        raise SystemExit("compatibility task set/status differs from the sidecar protocol")
    if report.get("fallbacks_applied"):
        raise SystemExit("the primary protocol cannot consume a fallback-resolved report")
    for row in report["tasks"]:
        verify_archive(row)
else:
    resolution = protocol.get("resolution", {})
    if resolution.get("primary_task") != {"index": 11, "name": "lift_pot"}:
        raise SystemExit("resolved protocol primary task drift")
    if resolution.get("fallback_task") != {"index": 25, "name": "place_can_basket"}:
        raise SystemExit("resolved protocol fallback task drift")
    if resolution.get("policy_metrics_inspected") is not False:
        raise SystemExit("fallback was not selected independently of policy metrics")
    for key in (
        "parent_scaleup_protocol", "parent_sidecar_protocol",
        "primary_failure_receipt", "fallback_archive_receipt",
        "fallback_pilot_report",
    ):
        verify_binding(resolution[key])
    failure = json.loads(Path(resolution["primary_failure_receipt"]["path"]).read_text(encoding="utf-8"))
    if failure.get("status") != "FAIL" or failure.get("task") != {"index": 11, "name": "lift_pot"}:
        raise SystemExit("bound lift_pot failure receipt is invalid")
    fallback_report_path = Path(sys.argv[3])
    if fallback_report_path.resolve() != Path(resolution["fallback_pilot_report"]["path"]).resolve():
        raise SystemExit("fallback pilot report path differs from the resolved protocol")
    fallback_report = json.loads(fallback_report_path.read_text(encoding="utf-8"))
    if (
        fallback_report.get("format") != "robotwin_geoeffect_fallback_pilot_v1"
        or fallback_report.get("status") != "PASS"
        or fallback_report.get("fallback_task") != {"index": 25, "name": "place_can_basket"}
        or fallback_report.get("policy_metrics_inspected") is not False
    ):
        raise SystemExit("fallback pilot report is not eligible")
    primary_rows = {int(row["task_index"]): row for row in report["tasks"]}
    for task_index, task_name in expected:
        if int(task_index) == 25:
            continue
        row = primary_rows.get(int(task_index))
        if row is None or row.get("task_name") != task_name or row.get("status") != "PASS":
            raise SystemExit(f"primary compatibility does not cover resolved task {task_name}")
        verify_archive(row)
    archive_receipt = json.loads(Path(resolution["fallback_archive_receipt"]["path"]).read_text(encoding="utf-8"))
    verify_binding(archive_receipt["official_clean_archive"])
PY
fi

if [[ "${ACTION}" == "audit" ]]; then
  "${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoproof_sidecars.py \
    --protocol "${PROTOCOL}" --mask-root "${MASK_ROOT}" \
    --geometry-root "${GEOMETRY_ROOT}" \
    --output "${AUDIT_ROOT}/sidecar_audit.json"
  exit 0
fi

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

# Native collection can run for hours.  Bash may read a script incrementally,
# so editing the live source while a collection is running can make a child
# observe a mixture of the old and new file.  Run every child from one frozen
# snapshot and pass REPO_ROOT explicitly because the snapshot lives under the
# artifact directory rather than scripts/mask/.
NATIVE_RUNNER_SOURCE="${REPO_ROOT}/scripts/mask/run_robotwin2_native_mask_task.sh"
NATIVE_RUNNER_DIR="${AUDIT_ROOT}/runtime/native_runner"
NATIVE_RUNNER="${NATIVE_RUNNER_DIR}/run_robotwin2_native_mask_task.sh"
mkdir -p "${NATIVE_RUNNER_DIR}"
NATIVE_RUNNER_TMP="${NATIVE_RUNNER}.tmp-$$"
cp "${NATIVE_RUNNER_SOURCE}" "${NATIVE_RUNNER_TMP}"
chmod 0444 "${NATIVE_RUNNER_TMP}"
mv -f "${NATIVE_RUNNER_TMP}" "${NATIVE_RUNNER}"
sha256sum "${NATIVE_RUNNER}" >"${NATIVE_RUNNER}.sha256"

env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" \
  "${PYTHON_BIN}" scripts/setup/audit_robotwin2_target3d_readiness.py \
    --require collection --robotwin-python "${PYTHON_BIN}" \
    --output-json "${AUDIT_ROOT}/collection_preflight.json" \
    >"${AUDIT_ROOT}/logs/collection_preflight.log"

if [[ "${ACTION}" == "preflight" ]]; then
  echo "[robotwin-geoeffect-sidecars:preflight] PASS tasks=${#TASK_INDICES[@]}"
  exit 0
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} == 8 )) || fail "expected exactly eight visible GPU identifiers"

echo "[robotwin-geoeffect-sidecars] prepare exact 50-episode replay inputs"
for position in "${!NEW_TASK_INDICES[@]}"; do
  task_index="${NEW_TASK_INDICES[position]}"
  task_name="${NEW_TASK_NAMES[position]}"
  replay_manifest="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/native_replay_manifest.json"
  if [[ ! -f "${replay_manifest}" ]]; then
    "${PYTHON_BIN}" scripts/mask/prepare_robotwin2_native_replay.py \
      --archive-root "${ARCHIVE_ROOT}" --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
      --task-config demo_clean_target_mask --task-index "${task_index}" \
      >"${AUDIT_ROOT}/logs/prepare_${task_name}.log" 2>&1
  fi
done

"${PYTHON_BIN}" - "${PROTOCOL}" "${ROBOTWIN_VENDOR_ROOT}" <<'PY'
import json, sys
from pathlib import Path
protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
root = Path(sys.argv[2])
for index, name in zip(
    protocol["dataset"]["task_indices"],
    protocol["dataset"]["task_names"],
    strict=True,
):
    manifest_path = root / "data" / name / "demo_clean_target_mask" / "native_replay_manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"missing full replay manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required = {
        "format": "robotwin_native_target_replay_v1",
        "task_name": name,
        "task_config": "demo_clean_target_mask",
        "num_seeds": 50,
        "num_trajectories": 50,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise SystemExit(f"{name}: replay manifest mismatch for {key}")
    source = Path(manifest["source_archive"])
    if not source.is_file() or source.stat().st_size != int(manifest["source_archive_size"]):
        raise SystemExit(f"{name}: full replay source is missing or changed size")
PY

for position in "${!TASK_INDICES[@]}"; do
  task_name="${TASK_NAMES[position]}"
  data_dir="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/data"
  count=0
  [[ -d "${data_dir}" ]] && count="$(find "${data_dir}" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)"
  (( count == 0 || count == 50 )) \
    || fail "partial full replay for ${task_name}: ${count}/50; preserve and inspect before retry"
done

echo "[robotwin-geoeffect-sidecars] collect ten new full tasks in two GPU batches"
for batch_start in 0 8; do
  pids=()
  batch_stop=$((batch_start + 8))
  (( batch_stop > ${#NEW_TASK_INDICES[@]} )) && batch_stop=${#NEW_TASK_INDICES[@]}
  for ((position=batch_start; position<batch_stop; position++)); do
    task_index="${NEW_TASK_INDICES[position]}"
    task_name="${NEW_TASK_NAMES[position]}"
    data_dir="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/data"
    count=0
    [[ -d "${data_dir}" ]] && count="$(find "${data_dir}" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)"
    if (( count == 50 )); then
      echo "[robotwin-geoeffect-sidecars] reuse ${task_name}: 50 episodes"
      continue
    fi
    log="${AUDIT_ROOT}/logs/collect_${task_name}.log"
    (
      env -u LOCAL_RANK -u RANK -u WORLD_SIZE \
        REPO_ROOT="${REPO_ROOT}" ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT}" \
        ROBOTWIN_DATA_ROOT="${DATA_ROOT}" ROBOTWIN_ROOT="${DATASET_ROOT}" \
        ROBOTWIN_PREP_ROOT="${PREP_ROOT}" ROBOTWIN_ARCHIVE_ROOT="${ARCHIVE_ROOT}" \
        ROBOTWIN_PYTHON="${PYTHON_BIN}" EXPORT_PYTHON="${PYTHON_BIN}" \
        EXPORT_AFTER_COLLECTION=false NATIVE_MASK_PILOT=false \
        ROBOTWIN_NATIVE_LOG_ROOT="${AUDIT_ROOT}/native_logs" \
        TASK_INDEX="${task_index}" GPU_ID="${GPU_IDS[position-batch_start]}" \
        bash "${NATIVE_RUNNER}" \
        >"${log}" 2>&1
    ) &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do if ! wait "${pid}"; then failed=1; fi; done
  (( failed == 0 )) || fail "one or more full native replays failed; inspect ${AUDIT_ROOT}/logs"
done

for position in "${!TASK_INDICES[@]}"; do
  task_name="${TASK_NAMES[position]}"
  data_dir="${ROBOTWIN_VENDOR_ROOT}/data/${task_name}/demo_clean_target_mask/data"
  count="$(find "${data_dir}" -maxdepth 1 -type f -name 'episode*.hdf5' | wc -l)"
  (( count == 50 )) || fail "full replay incomplete for ${task_name}: ${count}/50"
done

task_args=()
for task_index in "${TASK_INDICES[@]}"; do task_args+=(--task-index "${task_index}"); done

echo "[robotwin-geoeffect-sidecars] initialize combined 750-episode native mask store"
"${PYTHON_BIN}" scripts/mask/export_robotwin2_native_target_masks.py \
  --dataset-root "${DATASET_ROOT}" --archive-root "${ARCHIVE_ROOT}" \
  --native-root "${ROBOTWIN_VENDOR_ROOT}/data" \
  --native-task-config demo_clean_target_mask --output-dir "${MASK_ROOT}" \
  "${task_args[@]}" --observation-offsets 0 16 --initialize-only \
  >"${AUDIT_ROOT}/logs/export_masks_initialize.log" 2>&1

MASK_EXPORT_PLAN="$("${PYTHON_BIN}" - "${MASK_ROOT}" <<'PY'
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
processed = np.load(root / manifest["files"]["processed"], allow_pickle=False)
selected = np.load(
    root / manifest["files"]["selected_episode_indices"], allow_pickle=False
)
if processed.shape != (len(selected), 3):
    raise SystemExit(
        f"processed layout mismatch: processed={processed.shape} selected={len(selected)}"
    )
tasks_by_shard = {}
for task_index in sorted({int(value) // 550 for value in selected}):
    rows = np.flatnonzero(selected // 550 == task_index)
    if len(rows) != 50:
        raise SystemExit(f"task {task_index} has {len(rows)} selected episodes, expected 50")
    if not bool(processed[rows].all()):
        tasks_by_shard.setdefault(task_index % 8, []).append(task_index)
for shard_index, task_indices in sorted(tasks_by_shard.items()):
    print(f"{shard_index}\t{','.join(str(value) for value in task_indices)}")
PY
)"
mapfile -t MASK_EXPORT_ROWS <<<"${MASK_EXPORT_PLAN}"
if [[ -z "${MASK_EXPORT_PLAN}" ]]; then
  MASK_EXPORT_ROWS=()
  echo "[robotwin-geoeffect-sidecars] packed mask store already covers every task"
else
  echo "[robotwin-geoeffect-sidecars] resume only incomplete packed-mask shards: ${MASK_EXPORT_PLAN//$'\n'/; }"
fi
MASK_EXPORT_ATTEMPT="$(date -u +%Y%m%dT%H%M%SZ)"
pids=()
for row in "${MASK_EXPORT_ROWS[@]}"; do
  IFS=$'\t' read -r shard task_csv <<<"${row}"
  IFS=',' read -r -a incomplete_task_indices <<<"${task_csv}"
  process_task_args=()
  for task_index in "${incomplete_task_indices[@]}"; do
    process_task_args+=(--process-task-index "${task_index}")
  done
  "${PYTHON_BIN}" scripts/mask/export_robotwin2_native_target_masks.py \
    --dataset-root "${DATASET_ROOT}" --archive-root "${ARCHIVE_ROOT}" \
    --native-root "${ROBOTWIN_VENDOR_ROOT}/data" \
    --native-task-config demo_clean_target_mask --output-dir "${MASK_ROOT}" \
    "${task_args[@]}" --observation-offsets 0 16 \
    "${process_task_args[@]}" \
    --num-shards 8 --shard-index "${shard}" \
    >"${AUDIT_ROOT}/logs/export_masks_${MASK_EXPORT_ATTEMPT}_shard${shard}.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "${pid}"; then failed=1; fi; done
(( failed == 0 )) || fail "one or more packed-mask export shards failed"
"${PYTHON_BIN}" - "${MASK_ROOT}" <<'PY'
import json, sys
from pathlib import Path
from scripts.mask.generate_robotwin2_sam3_masks import _finalize_status
result = _finalize_status(Path(sys.argv[1]))
print(json.dumps(result, indent=2))
if result.get("status") != "complete" or result.get("processed_episode_camera_fraction") != 1.0:
    raise SystemExit("combined native mask store is incomplete")
PY

echo "[robotwin-geoeffect-sidecars] export exact official K/T without sensor depth"
if [[ ! -f "${GEOMETRY_ROOT}/manifest.json" ]]; then
  "${PYTHON_BIN}" scripts/geometry/export_robotwin2_official_raw.py export \
    --dataset-root "${DATASET_ROOT}" --archive-root "${ARCHIVE_ROOT}" \
    --output-dir "${GEOMETRY_ROOT}" --variants clean "${task_args[@]}" \
    --observation-offsets 0 16 \
    >"${AUDIT_ROOT}/logs/export_geometry.log" 2>&1
fi

"${PYTHON_BIN}" scripts/analysis/audit_robotwin_geoproof_sidecars.py \
  --protocol "${PROTOCOL}" --mask-root "${MASK_ROOT}" \
  --geometry-root "${GEOMETRY_ROOT}" \
  --output "${AUDIT_ROOT}/sidecar_audit.json" \
  >"${AUDIT_ROOT}/logs/sidecar_audit.log" 2>&1
echo "[robotwin-geoeffect-sidecars:done] ${AUDIT_ROOT}/sidecar_audit.json"
