#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_robotwin_e3_6k_common_8gpu_20260919.sh" shard1 "$@"
