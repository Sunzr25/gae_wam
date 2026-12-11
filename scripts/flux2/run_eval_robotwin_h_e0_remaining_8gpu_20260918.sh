#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_robotwin_h_dev_remaining_common_8gpu_20260918.sh" e0 "${1:-eval}"
