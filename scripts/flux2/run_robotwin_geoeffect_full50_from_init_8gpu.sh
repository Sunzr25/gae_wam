#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROBOTWIN_FULL50_INITIALIZATION=foundation_matched
export ROBOTWIN_FULL50_ARM="${ROBOTWIN_FULL50_ARM:-geoeffect_imagewam}"
exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_full50_epoch5_8gpu.sh" "$@"
