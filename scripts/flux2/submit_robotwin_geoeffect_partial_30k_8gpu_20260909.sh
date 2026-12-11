#!/usr/bin/env bash


set -euo pipefail
umask 022

cd /data/user/mask3dimagewam/maskimagewam
exec bash scripts/flux2/run_robotwin_geoeffect_partial_30k_8gpu_20260909.sh \
  train --accept-place-empty-cup-low-coverage
