#!/usr/bin/env bash

set -euo pipefail
case "${1:-train}" in
  train) MODE=train30k ;;
  preflight) MODE=preflight30k ;;
  *) echo 'Use train (default) or preflight' >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || { echo 'Unexpected extra arguments' >&2; exit 2; }
exec bash /data/user/mask3dimagewam/maskimagewam/scripts/flux2/run_robotwin_h_tuning_sched30k_8gpu_20260917.sh e3_weakagree "$MODE"
