#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"


export ROBOTWIN_MASK_LABEL_ACTION=pilot
exec bash "${SCRIPT_DIR}/run_robotwin2_sam3_official_full_8gpu.sh" "$@"
