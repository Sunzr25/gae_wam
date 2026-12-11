#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${GEOPROOF_PIPELINE_ACTION:-run}"

fail() {
  echo "[robotwin-geoproof-e2e:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "the preregistered pipeline requires NUM_GPUS=8"
case "${ACTION}" in
  preflight|run|train_only) ;;
  *) fail "GEOPROOF_PIPELINE_ACTION must be preflight, run, or train_only" ;;
esac

cd "${REPO_ROOT}"
if [[ "${ACTION}" == "preflight" ]]; then
  NUM_GPUS="${NUM_GPUS}" GEOPROOF_PREP_ACTION=preflight \
    bash scripts/data/run_robotwin2_geoproof_teacher_prep_8gpu.sh
  exit 0
fi

if [[ "${ACTION}" == "run" ]]; then
  NUM_GPUS="${NUM_GPUS}" GEOPROOF_PREP_ACTION=collect \
    bash scripts/data/run_robotwin2_geoproof_teacher_prep_8gpu.sh
else
  NUM_GPUS="${NUM_GPUS}" GEOPROOF_PREP_ACTION=audit \
    bash scripts/data/run_robotwin2_geoproof_teacher_prep_8gpu.sh
fi

REQUIRE_EXISTING_IMAGEWAM=false
if [[ "${ACTION}" == "train_only" ]]; then


  REQUIRE_EXISTING_IMAGEWAM=true
fi

NUM_GPUS="${NUM_GPUS}" GEOPROOF_MODE=train_and_audit GEOPROOF_CLOSED_LOOP=true \
  GEOPROOF_REQUIRE_EXISTING_IMAGEWAM="${REQUIRE_EXISTING_IMAGEWAM}" \
  bash scripts/flux2/run_robotwin_geoproof_fourway_8gpu.sh
