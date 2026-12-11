#!/usr/bin/env bash
set -euo pipefail


REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
ARTIFACT_ROOT="${GEOEFFECT_FALLBACK_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2}"
PARENT_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup_v1.json"
FAILURE_RECEIPT="${ARTIFACT_ROOT}/lift_pot_full_alignment_failure.json"
HF_CACHE_ROOT="${ROBOTWIN_HF_HOME:-${DATA_ROOT}/.cache/huggingface}"
TASK_INDEX=25
TASK_NAME=place_can_basket

fail() {
  echo "[geoeffect-fallback-download:error] $*" >&2
  exit 2
}

[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
for path in "${PARENT_PROTOCOL}" "${FAILURE_RECEIPT}"; do
  [[ -s "${path}" ]] || fail "missing fallback contract input: ${path}"
done
command -v flock >/dev/null 2>&1 || fail "flock is required"
mkdir -p "${ARTIFACT_ROOT}/logs" "${ARCHIVE_ROOT}" "${HF_CACHE_ROOT}"
exec {LOCK_FD}>"${ARTIFACT_ROOT}/.fallback_download.lock"
flock -n "${LOCK_FD}" || fail "another fallback download is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_CACHE_ROOT}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
cd "${REPO_ROOT}"

"${PYTHON_BIN}" - "${PARENT_PROTOCOL}" "${FAILURE_RECEIPT}" <<'PY'
import json, sys
from pathlib import Path

parent = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
failure = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
fallbacks = parent["development_15"]["fallbacks_by_primary_task"]
if fallbacks.get("lift_pot") != "place_can_basket":
    raise SystemExit("place_can_basket is not the preregistered lift_pot fallback")
if failure.get("format") != "robotwin_native_rgb_alignment_task_audit_v1":
    raise SystemExit("unexpected primary failure receipt format")
if failure.get("status") != "FAIL" or failure.get("task") != {"index": 11, "name": "lift_pot"}:
    raise SystemExit("primary failure receipt does not bind lift_pot FAIL")
if failure.get("summary", {}).get("failed_episodes", 0) <= 0:
    raise SystemExit("primary failure receipt contains no failed denominator")
PY

archive="${ARCHIVE_ROOT}/${TASK_NAME}/aloha-agilex_clean_50.zip"
if [[ ! -s "${archive}" ]]; then
  "${PYTHON_BIN}" - <<'PY'
from urllib.request import urlopen
with urlopen("https://huggingface.co", timeout=15) as response:
    if response.status != 200:
        raise SystemExit(f"Hugging Face connectivity returned {response.status}")
PY
fi

"${PYTHON_BIN}" scripts/mask/prepare_robotwin2_native_replay.py \
  --archive-root "${ARCHIVE_ROOT}" \
  --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
  --task-config demo_clean_target_mask_pilot \
  --task-index "${TASK_INDEX}" --download-missing \
  >"${ARTIFACT_ROOT}/logs/prepare_${TASK_NAME}_pilot.log" 2>&1

"${PYTHON_BIN}" - \
  "${PARENT_PROTOCOL}" "${FAILURE_RECEIPT}" "${archive}" \
  "${ROBOTWIN_VENDOR_ROOT}/data/${TASK_NAME}/demo_clean_target_mask_pilot/native_replay_manifest.json" \
  "${ARTIFACT_ROOT}/fallback_archive_receipt.json" <<'PY'
import hashlib, json, os, sys
from datetime import datetime, timezone
from pathlib import Path

def bound(path: Path):
    if not path.is_file() or path.stat().st_size <= 0:
        raise SystemExit(f"missing bound file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}

parent, failure, archive, replay, output = map(Path, sys.argv[1:])
value = {
    "format": "robotwin_geoeffect_fallback_archive_receipt_v1",
    "status": "PASS",
    "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    "primary_task": {"index": 11, "name": "lift_pot"},
    "fallback_task": {"index": 25, "name": "place_can_basket"},
    "selection_basis": "preregistered_fallback_after_full_replay_rgb_alignment_failure",
    "policy_metrics_inspected": False,
    "parent_protocol": bound(parent),
    "primary_failure_receipt": bound(failure),
    "official_clean_archive": bound(archive),
    "pilot_replay_manifest": bound(replay),
}
output.parent.mkdir(parents=True, exist_ok=True)
temporary = output.with_suffix(output.suffix + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, output)
print(json.dumps(value["official_clean_archive"], indent=2))
PY

echo "[geoeffect-fallback-download] PASS ${ARTIFACT_ROOT}/fallback_archive_receipt.json"
