#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"

export GEOEFFECT_SCALEUP_SIDECAR_PROTOCOL="${GEOEFFECT_SCALEUP_SIDECAR_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_sidecars_resolved_v2.json}"
export GEOEFFECT_SCALEUP_COMPATIBILITY_REPORT="${GEOEFFECT_SCALEUP_COMPATIBILITY_REPORT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_compatibility_v1/compatibility_report.json}"
export GEOEFFECT_SCALEUP_FALLBACK_PILOT_REPORT="${GEOEFFECT_SCALEUP_FALLBACK_PILOT_REPORT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/fallback_pilot_report.json}"
export GEOEFFECT_SCALEUP_MASK_ROOT="${GEOEFFECT_SCALEUP_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoeffect_scaleup15_resolved_v2}"
export GEOEFFECT_SCALEUP_GEOMETRY_ROOT="${GEOEFFECT_SCALEUP_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoeffect_scaleup15_resolved_v2}"
export GEOEFFECT_SCALEUP_SIDECAR_AUDIT_ROOT="${GEOEFFECT_SCALEUP_SIDECAR_AUDIT_ROOT:-${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_sidecars_resolved_v2}"

exec bash "${REPO_ROOT}/scripts/data/run_robotwin_geoeffect_scaleup15_sidecars_8gpu.sh" "$@"
