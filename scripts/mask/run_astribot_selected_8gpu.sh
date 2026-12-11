#!/usr/bin/env bash

set -euo pipefail
ASTRIBOT_BASE="${ASTRIBOT_BASE:-/data/user/mask3dimagewam}"
REPO_ROOT="${ASTRIBOT_BASE}/maskimagewam"
STAGING="${ASTRIBOT_STAGING:-${ASTRIBOT_BASE}/data/astribot_real_selected_sources_v2}"
RESULTS="${ASTRIBOT_RESULTS:-${ASTRIBOT_BASE}/data/astribot_real_masks/selected_1700_v2}"
PILOT_RESULTS="${ASTRIBOT_PILOT_RESULTS:-${RESULTS}}"
SAM_PYTHON="${ASTRIBOT_BASE}/envs/sam3/bin/python"
PHASE="${PHASE:-pilot}"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
profiles=(basketball pnp test_tubes unpack_parcel pen_cap fold_towel penholder pack_gift)
[ "$(nvidia-smi -L | awk 'END {print NR+0}')" -eq 8 ] || { echo 'Expected eight GPUs'; exit 2; }
for profile in "${profiles[@]}"; do
  [ -f "${STAGING}/${profile}_ready.json" ] || { echo "Staging incomplete: ${profile}"; exit 2; }
done
mkdir -p "${RESULTS}/logs"

roles_for() {
  case "$1" in
    unpack_parcel) echo 'target tool contents' ;;
    pen_cap) echo 'target pen_body' ;;
    pack_gift) echo 'target container' ;;
    *) echo 'target' ;;
  esac
}

run_one() {
  local profile="$1" split="$2" role="$3" devices="$4"
  local output="${RESULTS}/${profile}_${split}_${role}_v6"
  local height=144 width=256
  case "${profile}" in
    test_tubes|pen_cap|penholder) height=288; width=512 ;;
  esac
  echo "[selected-mask] start profile=${profile} split=${split} role=${role} gpus=${devices}"
  CUDA_VISIBLE_DEVICES="${devices}" REPO_ROOT="${REPO_ROOT}" \
  PROFILE="${profile}" MODE=selected TARGET_ROLE="${role}" \
  SOURCE_ROOT="${STAGING}/${profile}" SELECTION_MANIFEST="${STAGING}/selection/${profile}_${split}.jsonl" \
  MASK_OUTPUT_DIR="${output}" OUTPUT_ROOT="${RESULTS}" MASK_HEIGHT="${height}" MASK_WIDTH="${width}" \
  SAM_PYTHON="${SAM_PYTHON}" SAM3_REPO="${ASTRIBOT_BASE}/third_party/sam3" \
  SAM_CHECKPOINT="${ASTRIBOT_BASE}/checkpoints/sam3_modelscope/sam3.pt" \
    bash scripts/mask/run_astribot_sam3_collection.sh || return 1
  CUDA_VISIBLE_DEVICES="${devices}" "${SAM_PYTHON}" scripts/analysis/audit_astribot_teachers.py \
    --mask-store "${output}" --device cuda --output-json "${output}/teacher_audit.json" || return 1
  "${SAM_PYTHON}" scripts/mask/render_astribot_mask_store.py \
    --mask-store "${output}" --selected-position 0 --cell-width 320 --output "${output}/preview_first.jpg" || return 1
  echo "[selected-mask] complete profile=${profile} split=${split} role=${role} (3D calibration still required)"
}

pilot_profile() {
  local profile="$1" gpu="$2" role
  for role in $(roles_for "${profile}"); do
    run_one "${profile}" smoke "${role}" "${gpu}" || return 1
  done
}

if [ "${PHASE}" = pilot ]; then
  pids=()
  for gpu in "${!profiles[@]}"; do
    profile="${profiles[${gpu}]}"
    pilot_profile "${profile}" "${gpu}" > "${RESULTS}/logs/${profile}_pilot.log" 2>&1 &
    pids+=("$!")
    echo "[pilot] profile=${profile} gpu=${gpu} pid=$! log=${RESULTS}/logs/${profile}_pilot.log"
  done
  status=0
  for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
  exit "${status}"
elif [ "${PHASE}" != selected ]; then
  echo "PHASE must be pilot or selected" >&2
  exit 2
fi


for profile in "${profiles[@]}"; do
  for role in $(roles_for "${profile}"); do
    pilot="${PILOT_RESULTS}/${profile}_smoke_${role}_v6"
    if ! "${SAM_PYTHON}" - "${pilot}" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
if not (p/'audit.json').exists() or not (p/'teacher_audit.json').exists():
    print('[quality-hold] pilot incomplete:',p);sys.exit(1)
m=json.loads((p/'audit.json').read_text());t=json.loads((p/'teacher_audit.json').read_text())
passed=(m['processed_fraction']==1 and m['frame_fraction_at_least_one_view']>=.6
        and t['two_d']['implementation_checks_pass'] and t['two_d']['any_view_pair_valid']>=.5)
(p/'expansion_gate.json').write_text(json.dumps({'expand_masks':passed,'human_accuracy_verified':False,
    'rule':'complete, >=0.6 any-view frame coverage, >=0.5 2D pair coverage, finite identity/reverse checks',
    'three_d':'blocked_missing_calibration'},indent=2)+'\n')
print('[expansion-gate]',p,passed)
sys.exit(0 if passed else 1)
PY
    then
      echo "[quality-hold] ${profile}/${role}: refine/review pilot before full selected generation"
      continue
    fi
    for split in validation train; do
      run_one "${profile}" "${split}" "${role}" 0,1,2,3,4,5,6,7
    done
  done
done
echo '[selected-mask] workflow finished; inspect quality holds and teacher reports, not just the queue exit code.'
