#!/usr/bin/env bash
set -euo pipefail
umask 022
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../.."
export PYTHONPATH="${PWD}:${PWD}/src"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PROBE_PYTHON=/data/user/mask3dimagewam/.target3d_venv/bin/python
PROBE_OUTPUT=artifacts/mechanism_probe/20260915_r2
exec 9>"${PROBE_OUTPUT}/remaining.lock"
flock -n 9
"${PROBE_PYTHON}" -c 'import json; r=json.load(open("artifacts/mechanism_probe/20260915_r2/pilot_analysis/report.json")); assert r["status"]=="PASS" and r["completed_policy_queries"]==96 and r["all_actions_finite"] and r["zero_visible_views"]==0'
CUDA_VISIBLE_DEVICES='' "${PROBE_PYTHON}" scripts/analysis/run_mechanism_view_probe_20260915.py \
  prepare --output "${PROBE_OUTPUT}" --phase remaining
CUDA_VISIBLE_DEVICES=0 "${PROBE_PYTHON}" scripts/analysis/run_mechanism_view_probe_20260915.py \
  infer --output "${PROBE_OUTPUT}" --phase remaining
CUDA_VISIBLE_DEVICES='' "${PROBE_PYTHON}" scripts/analysis/summarize_mechanism_view_probe_20260915.py \
  --output "${PROBE_OUTPUT}" --phase all
