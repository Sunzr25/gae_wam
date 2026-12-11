#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ROBOTWIN_GEOEFFECT_PRIMARY_ARM=geoeffect
export ROBOTWIN_GEOEFFECT_PRIMARY_RUN_ID="robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r2-localstage"
export ROBOTWIN_LOCAL_STAGE_ROOT="/tmp/imagewam-robotwin-scaleup15-resolved-v2"

exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_primary_from_init_scaleup15_15k_8gpu.sh"
