#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_eval_robotwin_seed43_common_8gpu_20260916.sh" effectwam "${1:-preflight}"
