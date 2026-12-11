#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_ID=libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1
export LOSS_WEIGHT=0.02
export PREFLIGHT_ONLY=false
exec bash "${SCRIPT_DIR}/run_libero_geoeffect_direct_paper_matched_10epoch_8gpu.sh"
