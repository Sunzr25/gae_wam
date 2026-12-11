#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_robotwin_h_e3_dev10_common_8gpu_20260919.sh" shard4 "$@"
