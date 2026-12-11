#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=target3d_job_common.sh
source "${SCRIPT_DIR}/target3d_job_common.sh"

FIXTURE_ROOT="$(mktemp -d /tmp/target3d-preflight.XXXXXX)"
cleanup() {
  case "${FIXTURE_ROOT}" in
    /tmp/target3d-preflight.*) rm -rf -- "${FIXTURE_ROOT}" ;;
  esac
}
trap cleanup EXIT

PREFLIGHT_PYTHON="${PREFLIGHT_PYTHON:-python}"
"${PREFLIGHT_PYTHON}" - "${FIXTURE_ROOT}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for name in ("flux2-src", "qwen", "mask", "geometry", "output"):
    (root / name).mkdir()
for name in ("flux2-model.safetensors", "ae.safetensors", "action-init.pt"):
    (root / name).touch()
(root / "qwen" / "fixture.qwen3_flux2_len512.pt").touch()

files = {}
for name in ("masks", "valid", "confidence", "episode_starts", "episode_ends"):
    relative = f"{name}.npy"
    (root / "mask" / relative).touch()
    files[name] = relative
(root / "mask" / "manifest.json").write_text(
    json.dumps(
        {
            "format": "packed_frames_v1",
            "status": "complete",
            "num_frames": 2,
            "num_cameras": 2,
            "observation_offsets": [0, 16],
            "files": files,
        }
    ),
    encoding="utf-8",
)

files = {}
for name in (
    "intrinsics",
    "world_to_camera",
    "view_valid",
    "pseudo_depth",
    "pseudo_depth_valid",
):
    relative = f"{name}.npy"
    (root / "geometry" / relative).touch()
    files[name] = relative
(root / "geometry" / "manifest.json").write_text(
    json.dumps(
        {
            "format": "target_geometry_v1",
            "status": "complete",
            "num_frames": 2,
            "num_cameras": 2,
            "observation_offsets": [0, 16],
            "files": files,
        }
    ),
    encoding="utf-8",
)
PY

FLUX2_SRC="${FIXTURE_ROOT}/flux2-src"
FLUX2_MODEL_PATH="${FIXTURE_ROOT}/flux2-model.safetensors"
FLUX2_AE_MODEL_PATH="${FIXTURE_ROOT}/ae.safetensors"
ACTION_INIT="${FIXTURE_ROOT}/action-init.pt"
QWEN_CACHE_DIR="${FIXTURE_ROOT}/qwen"
MASK_SIDECAR_DIR="${FIXTURE_ROOT}/mask"
GEOMETRY_SIDECAR_DIR="${FIXTURE_ROOT}/geometry"
PREFLIGHT_GPU_COUNT=1
TARGET3D_EXECUTE=false
SKIP_TRAIN_ENV_PREFLIGHT=true
export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH ACTION_INIT QWEN_CACHE_DIR
export MASK_SIDECAR_DIR GEOMETRY_SIDECAR_DIR PREFLIGHT_GPU_COUNT TARGET3D_EXECUTE
export SKIP_TRAIN_ENV_PREFLIGHT

target3d_preflight libero 1
PREFLIGHT_PYTHON="${PREFLIGHT_PYTHON}" \
"${PREFLIGHT_PYTHON}" - "${GEOMETRY_SIDECAR_DIR}" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
path = root / "manifest.json"
value = json.loads(path.read_text(encoding="utf-8"))
for name in ("pseudo_depth", "pseudo_depth_valid"):
    relative = value["files"].pop(name)
    (root / relative).unlink()
path.write_text(json.dumps(value), encoding="utf-8")
PY
REQUIRE_PSEUDO_DEPTH=false target3d_validate_sidecars 2
if REQUIRE_PSEUDO_DEPTH=true target3d_validate_sidecars 2 >/dev/null 2>&1; then
  target3d_die "Pseudo-depth-required preflight unexpectedly accepted a geometry-only sidecar."
fi
marker="${FIXTURE_ROOT}/must-not-exist"
target3d_run_or_plan dry-run-safety touch "${marker}"
if [ -e "${marker}" ]; then
  target3d_die "Plan mode unexpectedly executed its command."
fi
echo "[target3d:test] synthetic preflight and no-execute dry run passed."
