#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NUM_GPUS=8
export ROBOTWIN_SCALEUP15_MODE=geoeffect_only
exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_scaleup15_resolved_threeway_epoch5_8gpu.sh" "$@"
