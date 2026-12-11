#!/usr/bin/env bash

set -uo pipefail
BASE=/data/user/mask3dimagewam
cd "$BASE/maskimagewam" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
PYTHON="$BASE/.target3d_venv/bin/python"
MODEL=/data/user/projects/astribot_simulation/astribot_descriptions/mjcf/astribot_s1_mjcf/astribot_s1_with_gripper_without_texture.xml
REPORTS=artifacts/reports/astribot_mask_budget_v4_20260907/three_d_prior_diagnostics_r2
status=0
for profile in unpack_parcel fold_towel penholder pack_gift; do
  if [ ! -f "$BASE/data/astribot_real_masks/selected_budget_1700_v4/${profile}_validation_target_v7/teacher_audit.json" ]; then
    echo "[3D DEFERRED] $profile validation masks not ready; no diagnostics run."
    exit 0
  fi
done
for profile in basketball pnp test_tubes unpack_parcel fold_towel penholder pack_gift; do
  case "$profile" in
    basketball|pnp|test_tubes) store="$BASE/data/astribot_real_masks/selected_3000_v3/${profile}_validation_target_v6";;
    *) store="$BASE/data/astribot_real_masks/selected_budget_1700_v4/${profile}_validation_target_v7";;
  esac
  if [ ! -f "$store/teacher_audit.json" ]; then
    echo "[3D HOLD] $profile validation masks incomplete"; status=1; continue
  fi
  "$PYTHON" scripts/analysis/diagnose_astribot_3d_prior.py --mask-store "$store" \
    --model "$MODEL" --output-json "$REPORTS/$profile.json" || status=1
done
echo '[3D HOLD] pen_cap/target remains quality-held; pen_body is a separate role.'
echo '[3D diagnostics] Uncalibrated simulation priors; diagnostics are not teacher accuracy certification. No training.'
exit "$status"
