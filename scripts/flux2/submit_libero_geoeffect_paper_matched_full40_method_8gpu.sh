#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EVAL_ACTION=method
export PAIR_ID=libero-geoeffect-paper-e10-seed42-full40-t0-24-r1
export METHOD_RUN_ID=libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1
export PREFLIGHT_ONLY=false
exec bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"
