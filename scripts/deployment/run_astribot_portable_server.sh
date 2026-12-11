#!/usr/bin/env bash

set -euo pipefail
DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEPLOY_PYTHON="${IMAGEWAM_PYTHON:-python3}"
MODE="${1:-preflight}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in preflight|serve) ;; *) echo 'Expected preflight or serve' >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$DEPLOY_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$MODE" == preflight ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec "$DEPLOY_PYTHON" -m scripts.deployment.astribot_imagewam_server "$MODE" "$@"
