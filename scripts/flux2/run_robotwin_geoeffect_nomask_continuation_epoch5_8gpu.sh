#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export NUM_GPUS=8
export ROBOTWIN_SCALEUP15_CONTRACT_VARIANT=resolved_v2
export ROBOTWIN_SCALEUP15_MODE=geoeffect_nomask_only
export ROBOTWIN_SCALEUP15_PREFLIGHT_ONLY=false

exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_scaleup15_threeway_epoch5_8gpu.sh" "$@"
