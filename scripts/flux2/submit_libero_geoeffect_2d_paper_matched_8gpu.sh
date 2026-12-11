#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LAUNCH_LOG_DIR="${REPO_ROOT}/artifacts/launcher_logs"
mkdir -p "${LAUNCH_LOG_DIR}"
LAUNCH_LOG="${LAUNCH_LOG_DIR}/libero-geoeffect-2d-paper-matched-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "${LAUNCH_LOG}") 2>&1
echo "[libero-geoeffect-2d-submit] launch_log=${LAUNCH_LOG}"

export METHOD_VARIANT=2d
export RUN_ID="${RUN_ID:-libero-geoeffect-2d-paper-matched-e10-lw0p02-seed42-r2}"
export LOSS_WEIGHT=0.02
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
exec bash "${SCRIPT_DIR}/run_libero_geoeffect_paper_matched_10epoch_8gpu.sh"
