#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export HF_CLI="${HF_CLI:-/data/user/mask3dimagewam/envs/sam3/bin/hf}"
export ROBOTWIN_DATASET_ID="${ROBOTWIN_DATASET_ID:-lerobot/robotwin_unified}"
export ROBOTWIN_DATASET_REVISION="${ROBOTWIN_DATASET_REVISION:-1287871839fae2296bc27b88a5457c3e1eba8e1f}"
export ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
export ROBOTWIN_OUTPUT_DIR="${ROBOTWIN_OUTPUT_DIR:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
export ROBOTWIN_HF_HOME="${ROBOTWIN_HF_HOME:-${ROBOTWIN_DATA_ROOT}/.cache/huggingface}"
export HF_HOME="${ROBOTWIN_HF_HOME}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_XET_CACHE="${HF_HOME}/xet"
export HF_MAX_WORKERS="${HF_MAX_WORKERS:-8}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"

if [ ! -x "${HF_CLI}" ]; then
  echo "Hugging Face CLI not found or not executable: ${HF_CLI}" >&2
  exit 2
fi

mkdir -p "${ROBOTWIN_OUTPUT_DIR}" "${HF_HOME}"

python - "${ROBOTWIN_DATA_ROOT}" <<'PY'
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(root).free
required = 100 * 1024**3
print(f"robotwin_download_free_bytes={free}")
if free < required:
    raise SystemExit(
        f"RoboTwin download requires at least 100 GiB free; only {free / 1024**3:.1f} GiB available"
    )
PY

echo "dataset=${ROBOTWIN_DATASET_ID}"
echo "revision=${ROBOTWIN_DATASET_REVISION}"
echo "output_dir=${ROBOTWIN_OUTPUT_DIR}"
echo "hf_home=${HF_HOME}"
echo "hf_hub_disable_xet=${HF_HUB_DISABLE_XET}"
echo "max_workers=${HF_MAX_WORKERS}"

"${HF_CLI}" download "${ROBOTWIN_DATASET_ID}" \
  --repo-type dataset \
  --revision "${ROBOTWIN_DATASET_REVISION}" \
  --local-dir "${ROBOTWIN_OUTPUT_DIR}" \
  --max-workers "${HF_MAX_WORKERS}"

python - "${ROBOTWIN_OUTPUT_DIR}" "${ROBOTWIN_DATASET_REVISION}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
revision = sys.argv[2]
required = [
    root / "meta" / "info.json",
    root / "meta" / "tasks.parquet",
    root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit(f"RoboTwin download is missing required files: {missing}")

info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
summary = {
    "dataset_id": "lerobot/robotwin_unified",
    "revision": revision,
    "total_episodes": info.get("total_episodes"),
    "total_frames": info.get("total_frames"),
    "total_task_descriptions": info.get("total_tasks"),
    "fps": info.get("fps"),
}
print(json.dumps(summary, indent=2))
PY

echo "RoboTwin 2.0 all-task download complete: ${ROBOTWIN_OUTPUT_DIR}"
