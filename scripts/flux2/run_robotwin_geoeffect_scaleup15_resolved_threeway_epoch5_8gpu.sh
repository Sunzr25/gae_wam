#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ROBOTWIN_SCALEUP15_CONTRACT_VARIANT=resolved_v2
exec bash "${REPO_ROOT}/scripts/flux2/run_robotwin_geoeffect_scaleup15_threeway_epoch5_8gpu.sh" "$@"
