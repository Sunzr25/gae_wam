#!/usr/bin/env bash

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${IMAGEWAM_PYTHON:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
MODE="${1:-preflight}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in preflight|serve) ;; *) echo 'Expected preflight or serve' >&2; exit 2 ;; esac
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/artifacts/runtime/astribot-deployment-py311${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$MODE" == preflight ]]; then export CUDA_VISIBLE_DEVICES=''; fi
exec "$PYTHON" "$REPO/../vla_server/scripts/infer/serve_imagewam.py" "$MODE" "$@"
