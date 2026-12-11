#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_robotwin_e1_30k_common_8gpu_20260919.sh" shard4 "$@"
