#!/usr/bin/env bash

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
OUTPUT="${1:?Supply a NEW output directory}"
if [[ -e "$OUTPUT" ]]; then echo "Refusing existing output: $OUTPUT" >&2; exit 2; fi
mkdir -p "$OUTPUT"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$REPO:$REPO/artifacts/runtime/astribot-deployment-py311${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${IMAGEWAM_PYTHON:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
for profile in basketball fold_towel penholder pack_gift; do
  for method in imagewam geoeffect; do
    "$PYTHON" -m scripts.deployment.validate_astribot_runtime_20260918 \
      --profile "$profile" --method "$method" --output "$OUTPUT/${profile}_${method}" \
      > "$OUTPUT/${profile}_${method}.log" 2>&1
    echo "Completed $profile/$method"
  done
done
