#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_eval_robotwin_e3_i1_30k_seed42_common_8gpu_20260921.sh" e3 shard3 "$@"
