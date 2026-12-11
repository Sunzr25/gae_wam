#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${ROBOTWIN_DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
ARCHIVE_ROOT="${ROBOTWIN_ARCHIVE_ROOT:-${PREP_ROOT}/official_raw_clean}"
OUTPUT_DIR="${GEOMETRY_OUTPUT_DIR:-${PREP_ROOT}/robotwin_target_geometry_clean_v1}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

args=(
  export
  --dataset-root "${DATASET_ROOT}"
  --archive-root "${ARCHIVE_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --variants clean
  --observation-offsets 0 16
)
if [ "${DOWNLOAD_MISSING:-true}" = "true" ]; then args+=(--download-missing); fi
if [ "${DISCARD_DOWNLOADED:-false}" = "true" ]; then args+=(--discard-downloaded); fi

mkdir -p "${PREP_ROOT}" "${ARCHIVE_ROOT}"
echo "[robotwin-geometry] dataset=${DATASET_ROOT} archives=${ARCHIVE_ROOT} output=${OUTPUT_DIR}"
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src" "${PYTHON_BIN}" \
  scripts/geometry/export_robotwin2_official_raw.py "${args[@]}"
