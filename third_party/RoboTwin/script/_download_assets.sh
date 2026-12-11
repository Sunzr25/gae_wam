#!/usr/bin/env bash
set -euo pipefail

# The upstream helper downloaded mutable ``main``, unzipped directly into the
# live tree, and deleted the only archives even if extraction was interrupted.
# Delegate to the project's pinned, resumable, missing-only installer instead.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

ROBOTWIN_DOWNLOAD_SCOPE=assets \
  bash "${REPO_ROOT}/scripts/setup/run_prepare_robotwin2_day10_assets.sh" "$@"

cd "${SCRIPT_DIR}/.."
echo "Configuring embodiment paths ..."
# Preserve the official template substitution while making the generated
# configs atomic, idempotent and conflict-safe on the shared filesystem.
PYTHON_BIN="${PYTHON_BIN:-python}"
PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/setup/prepare_robotwin2_planner_configs.py" \
  --robotwin-root "${SCRIPT_DIR}/.."
