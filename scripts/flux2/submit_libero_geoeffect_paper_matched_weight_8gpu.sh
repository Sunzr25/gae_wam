#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [[ "$#" -ne 1 ]]; then
  echo "usage: bash $0 {0.01|0.05}" >&2
  exit 2
fi
LOSS_WEIGHT="$1"
case "${LOSS_WEIGHT}" in
  0.01) LOSS_TAG="0p01" ;;
  0.05) LOSS_TAG="0p05" ;;
  *)
    echo "[libero-geoeffect-weight-submit:error] weight must be 0.01 or 0.05; got ${LOSS_WEIGHT}" >&2
    exit 2
    ;;
esac

LAUNCH_LOG_DIR="${REPO_ROOT}/artifacts/launcher_logs"
mkdir -p "${LAUNCH_LOG_DIR}"
LAUNCH_LOG="${LAUNCH_LOG_DIR}/libero-geoeffect-paper-lw${LOSS_TAG}-$(date -u +%Y%m%dT%H%M%SZ).log"
exec > >(tee -a "${LAUNCH_LOG}") 2>&1

echo "[libero-geoeffect-weight-submit] weight=${LOSS_WEIGHT} launch_log=${LAUNCH_LOG}"
export METHOD_VARIANT=2d3d
export LOSS_WEIGHT
export RUN_ID="libero-geoeffect-paper-matched-e10-lw${LOSS_TAG}-seed42-r1"
export OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs"
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
exec bash "${SCRIPT_DIR}/run_libero_geoeffect_paper_matched_10epoch_8gpu.sh"
