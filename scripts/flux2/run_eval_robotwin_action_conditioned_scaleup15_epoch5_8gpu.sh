#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ACTION_CONDITIONED_MODE=eval_only
exec bash "${SCRIPT_DIR}/run_robotwin_action_conditioned_scaleup15_epoch5_8gpu.sh"
