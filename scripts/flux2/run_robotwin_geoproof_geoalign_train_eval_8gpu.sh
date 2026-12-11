#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
RUN_ID="${GEOPROOF_RUN_ID:-robotwin-geoproof-fourway-s500-seed42-r1}"
OUTPUT_ROOT="${GEOPROOF_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoproof}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoproof_${RUN_ID}"
STEP_TAG="step_000500"
PREFLIGHT_ONLY="${GEOPROOF_DRIVER_PREFLIGHT_ONLY:-false}"

fail() {
  echo "[robotwin-geoproof-geoalign:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "this formal run requires NUM_GPUS=8"
case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) fail "GEOPROOF_DRIVER_PREFLIGHT_ONLY must be true or false" ;;
esac

declare -A FIRST_THREE_RUNS=(
  [imagewam]="${RUN_ROOT}/imagewam"
  [mask_imagewam]="${RUN_ROOT}/mask_imagewam"
  [target3d_v54_imagewam]="${RUN_ROOT}/target3d_v54_imagewam"
)

for label in imagewam mask_imagewam target3d_v54_imagewam; do
  checkpoint="${FIRST_THREE_RUNS[${label}]}/checkpoints/weights/${STEP_TAG}.pt"
  summary="${RESULT_ROOT}/closed_loop_${label}/summary.json"
  [[ -s "${checkpoint}" ]] || fail "missing completed ${label} checkpoint: ${checkpoint}"
  [[ -s "${summary}" ]] || fail "missing completed ${label} closed-loop summary: ${summary}"
done


GEOPROOF_FIRST3_RESULT_ROOT="${RESULT_ROOT}" \
  "${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["GEOPROOF_FIRST3_RESULT_ROOT"])
labels = ("imagewam", "mask_imagewam", "target3d_v54_imagewam")
expected_tasks = [
    "adjust_bottle",
    "beat_block_hammer",
    "handover_block",
    "open_microwave",
    "scan_object",
]
contracts = []
for label in labels:
    path = root / f"closed_loop_{label}" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    contract = payload["contract"]
    assert contract["seed"] == 42, (label, contract)
    assert contract["eval_num_episodes"] == 5, (label, contract)
    assert contract["action_horizon"] == 16, (label, contract)
    assert contract["replan_steps"] == 16, (label, contract)
    assert contract["num_inference_steps"] == 10, (label, contract)
    assert contract["robotwin_camera_layout"] == "compact_288x256", (label, contract)
    assert payload["phases"] == ["clean"], (label, payload["phases"])
    assert [row["task_name"] for row in payload["per_task"]] == expected_tasks
    contracts.append({k: v for k, v in contract.items() if k != "checkpoint"})
assert contracts[0] == contracts[1] == contracts[2]
print("[robotwin-geoproof-geoalign] first-three matched evaluation contract: PASS")
PY

mkdir -p "${RUN_ROOT}/logs"
if ! flock -n "${RUN_ROOT}/.fourway.lock" -c true; then
  fail "another four-way pipeline currently owns ${RUN_ROOT}/.fourway.lock"
fi

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[robotwin-geoproof-geoalign:preflight] PASS run_root=${RUN_ROOT}"
  exit 0
fi

SESSION_TAG="$(date -u +%Y%m%dT%H%M%SZ)"
DRIVER_LOG="${RUN_ROOT}/logs/geoalign_train_eval_driver_${SESSION_TAG}.log"
GEOALIGN_LOG="${RUN_ROOT}/logs/train_geoalign_imagewam.log"
GEOALIGN_CHECKPOINT="${RUN_ROOT}/geoalign_imagewam/checkpoints/weights/${STEP_TAG}.pt"

if [[ -s "${GEOALIGN_CHECKPOINT}" ]]; then
  PIPELINE_MODE="audit_only"
  echo "[robotwin-geoproof-geoalign] reuse completed GeoAlign checkpoint; evaluation only"
else
  PIPELINE_MODE="train_and_audit"
  echo "[robotwin-geoproof-geoalign] GeoAlign checkpoint missing; training then evaluation"
fi

echo "[robotwin-geoproof-geoalign] starting mode=${PIPELINE_MODE}"
echo "[robotwin-geoproof-geoalign] detailed_log=${DRIVER_LOG}"

(
  NUM_GPUS="${NUM_GPUS}" \
  GEOPROOF_MODE="${PIPELINE_MODE}" \
  GEOPROOF_CLOSED_LOOP=true \
  GEOPROOF_REQUIRE_EXISTING_IMAGEWAM=true \
  GEOPROOF_RUN_ID="${RUN_ID}" \
    bash scripts/flux2/run_robotwin_geoproof_fourway_8gpu.sh
) >"${DRIVER_LOG}" 2>&1 &
pipeline_pid=$!

terminate_pipeline() {
  kill "${pipeline_pid}" 2>/dev/null || true
  wait "${pipeline_pid}" 2>/dev/null || true
}
trap terminate_pipeline INT TERM


while kill -0 "${pipeline_pid}" 2>/dev/null; do
  sleep 60
  if [[ -f "${RUN_ROOT}/geoalign_imagewam/checkpoints/weights/${STEP_TAG}.pt" ]]; then
    progress="checkpoint=${STEP_TAG}; audit/evaluation phase"
  elif [[ -f "${GEOALIGN_LOG}" ]]; then
    progress="$(grep -oE 'step=[0-9]+/500' "${GEOALIGN_LOG}" | tail -n 1 || true)"
    progress="${progress:-initializing GeoAlign training}"
  else
    progress="preflight/initialization"
  fi
  echo "[robotwin-geoproof-geoalign:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${progress}"
done

status=0
wait "${pipeline_pid}" || status=$?
trap - INT TERM
if (( status != 0 )); then
  echo "[robotwin-geoproof-geoalign:error] pipeline exited status=${status}; tail follows" >&2
  tail -n 100 "${DRIVER_LOG}" >&2 || true
  exit "${status}"
fi

[[ -s "${RUN_ROOT}/geoalign_imagewam/checkpoints/weights/${STEP_TAG}.pt" ]] \
  || fail "pipeline returned without the GeoAlign ${STEP_TAG} checkpoint"
[[ -s "${RESULT_ROOT}/closed_loop_geoalign_imagewam/summary.json" ]] \
  || fail "pipeline returned without the GeoAlign closed-loop summary"
[[ -s "${RUN_ROOT}/closed_loop_comparison.json" ]] \
  || fail "pipeline returned without the four-way closed-loop comparison"

echo "[robotwin-geoproof-geoalign:done] checkpoint=${RUN_ROOT}/geoalign_imagewam/checkpoints/weights/${STEP_TAG}.pt"
echo "[robotwin-geoproof-geoalign:done] comparison=${RUN_ROOT}/closed_loop_comparison.json"
