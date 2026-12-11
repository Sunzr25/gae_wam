#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."
: "${TASK:?Set TASK to the reviewed Astribot task configuration; no simulation default}"
case "${TASK}" in astribot_*) ;; *) echo 'Requires an Astribot task, not a simulation task.' >&2; exit 2 ;; esac
[ -f "configs/task/${TASK}.yaml" ] || { echo "Astribot task not implemented/reviewed: ${TASK}" >&2; exit 2; }


exec timeout --signal=TERM --kill-after=60s 129540s \
  bash scripts/flux2/train_flux2_klein_imagewam.sh 8 "$@" \
    max_steps=20000 max_wall_time_seconds=115200 \
    save_every=2000 eval_every=2000 keep_latest_state_only=true
