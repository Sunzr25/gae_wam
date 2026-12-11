#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ROBOTWIN_FULL50_SIDECAR_ACTION=collect
exec bash "${SCRIPT_DIR}/run_robotwin_geoeffect_full50_sidecars_8gpu.sh" "$@"
