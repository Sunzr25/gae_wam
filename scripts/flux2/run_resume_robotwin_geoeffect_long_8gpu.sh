#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


exec env \
  NUM_GPUS="${NUM_GPUS:-8}" \
  ROBOTWIN_LONG_MODE=train_only \
  ROBOTWIN_LONG_TRAIN_ARM=geoeffect_imagewam \
  ROBOTWIN_LONG_STEPS=30000 \
  ROBOTWIN_LONG_STOP_AFTER_STEPS= \
  ROBOTWIN_LONG_SEED=42 \
  ROBOTWIN_LONG_PREFLIGHT_ONLY=false \
  ROBOTWIN_LONG_GATE_AFTER_GEOEFFECT=false \
  ROBOTWIN_LONG_PROTOCOL="${REPO_ROOT}/configs/eval/robotwin_geoeffect_threeway_long_v1.json" \
  bash scripts/flux2/run_robotwin_geoeffect_threeway_long_8gpu.sh
