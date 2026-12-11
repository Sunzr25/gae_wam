#!/usr/bin/env bash

set -uo pipefail
BASE=/data/user/mask3dimagewam
cd "${BASE}/maskimagewam" || exit 1
export PYTHONPATH=.:src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PYTHON="${BASE}/.target3d_venv/bin/python"
MODEL=/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml
RESULTS="${BASE}/data/astribot_real_masks/selected_3000_v3"
REPORTS=artifacts/astribot_real_masks/selection_3000_v3/three_d_prior_diagnostics
status=0
for profile in basketball pnp test_tubes unpack_parcel pen_cap fold_towel penholder pack_gift; do
  store="${RESULTS}/${profile}_validation_target_v6"
  if [ ! -f "${store}/teacher_audit.json" ]; then
    echo "[3D HOLD] ${profile}: full validation masks incomplete or quality-held"
    status=1
    continue
  fi
  "${PYTHON}" scripts/analysis/diagnose_astribot_3d_prior.py \
    --mask-store "${store}" --model "${MODEL}" \
    --output-json "${REPORTS}/${profile}.json" || status=1
done
echo '[3D diagnostics finished] Simulation mounting priors remain uncalibrated; no training admission.'
exit "${status}"
