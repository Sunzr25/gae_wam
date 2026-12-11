#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

NUM_GPUS=8 bash scripts/data/prepare_robotwin_geoeffect_nomask_continuation_100ep_seeds_8gpu.sh
exec env NUM_GPUS=8 bash scripts/flux2/run_eval_robotwin_geoeffect_nomask_continuation_dual_100ep_8gpu.sh
