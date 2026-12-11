#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ROBOTWIN_FROM_INIT_ARM=selfwam_style
export ROBOTWIN_FROM_INIT_PREFLIGHT_ONLY=false
export NUM_GPUS=8
exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_from_init_scaleup15_epoch5_8gpu.sh" "$@"
