#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "${SCRIPT_DIR}/run_robotwin_geoeffect_nomask_continuation_epoch5_8gpu.sh" "$@"
exec bash "${SCRIPT_DIR}/run_eval_robotwin_geoeffect_nomask_continuation_threeway_8gpu.sh"
