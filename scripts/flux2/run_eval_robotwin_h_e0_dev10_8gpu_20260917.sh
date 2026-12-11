#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_eval_robotwin_h_dev_common_8gpu_20260917.sh" e0 "${1:-eval}"
