#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${CHECKPOINT_LOSS_GATE_PREFLIGHT_ONLY:-false}"
RUN_ID="${ROBOTWIN_LOSS_GATE_RUN_ID:-robotwin-geoeffect-threeway-s30000-seed42-r1}"
OUTPUT_ROOT="${ROBOTWIN_LOSS_GATE_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
ARM_ROOT="${RUN_ROOT}/geoeffect_imagewam"
PROTOCOL="${ROBOTWIN_LOSS_GATE_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_checkpoint_loss_gate_v1.json}"
GATE_ROOT="${ROBOTWIN_LOSS_GATE_ROOT:-${ARM_ROOT}/checkpoint_diagnostics/loss_gate_v1}"
ENDPOINT_SUMMARY="${ROBOTWIN_ENDPOINT_SWEEP_SUMMARY:-${ARM_ROOT}/checkpoint_diagnostics/endpoint_sweep_v1/summary.json}"
CONFIG="${ROBOTWIN_LOSS_GATE_CONFIG:-${ARM_ROOT}/config.step_002500.yaml}"
ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
MASK_ROOT="${ROBOTWIN_LOSS_GATE_MASK_ROOT:-${PREP_ROOT}/robotwin_native_target_masks_geoproof5_clean_v1}"
GEOMETRY_ROOT="${ROBOTWIN_LOSS_GATE_GEOMETRY_ROOT:-${PREP_ROOT}/robotwin_target_geometry_geoproof5_clean_v1}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
STEPS=(2500 5000 7500 10000 12500 15000 17500 20000 22500)

fail() {
  echo "[robotwin-loss-gate:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "checkpoint loss gate requires exactly eight GPUs"
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "CHECKPOINT_LOSS_GATE_PREFLIGHT_ONLY must be true or false" ;; esac
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] \
  || fail "missing pinned LeRobot source: ${LEROBOT_SRC}/src/lerobot"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
for path in "${PROTOCOL}" "${CONFIG}" "${MASK_ROOT}/manifest.json" \
  "${GEOMETRY_ROOT}/manifest.json" "${DATASET_STATS}"; do
  [[ -s "${path}" ]] || fail "missing loss-gate input: ${path}"
done
for step in "${STEPS[@]}"; do
  tag="$(printf 'step_%06d' "${step}")"
  [[ -s "${ARM_ROOT}/checkpoints/weights/${tag}.pt" ]] \
    || fail "missing checkpoint: ${ARM_ROOT}/checkpoints/weights/${tag}.pt"
done

mkdir -p "${GATE_ROOT}/logs"
exec {LOCK_FD}>"${GATE_ROOT}/.loss_gate.lock"
flock -n "${LOCK_FD}" || fail "another checkpoint loss gate is active"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1

"${PYTHON_BIN}" - "${PROTOCOL}" "${STEPS[@]}" <<'PY'
import json
import sys
from pathlib import Path

protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
steps = [int(value) for value in sys.argv[2:]]
if protocol.get("format") != "robotwin_geoeffect_checkpoint_loss_gate_v1":
    raise SystemExit("unexpected loss-gate protocol format")
if protocol.get("status") != "preregistered_before_first_run":
    raise SystemExit("loss-gate protocol is not preregistered")
if [int(value) for value in protocol.get("checkpoints", [])] != steps:
    raise SystemExit("checkpoint list differs from preregistration")
expected = {
    "selection_strategy": "uniform_without_replacement",
    "num_samples": 128,
    "selection_seed": 42,
    "noise_repeats": 3,
    "batch_size": 4,
    "model_mode": "eval",
    "augmentation": "none",
    "restore_checkpoint_training_step": True,
}
actual = protocol.get("validation_loss", {})
for key, value in expected.items():
    if actual.get(key) != value:
        raise SystemExit(f"loss-gate contract mismatch for {key}: {actual.get(key)!r}")
from lerobot.datasets.lerobot_dataset import LeRobotDataset
print(f"[robotwin-loss-gate] protocol/import preflight PASS: {LeRobotDataset.__module__}")
PY

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[robotwin-loss-gate:preflight] PASS root=${GATE_ROOT}"
  exit 0
fi
[[ -s "${ENDPOINT_SUMMARY}" ]] \
  || fail "endpoint sweep must finish first: ${ENDPOINT_SUMMARY}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} == 8 )) || fail "expected eight visible GPU identifiers"

run_one() {
  local step="$1"
  local gpu_id="$2"
  local tag report log checkpoint
  tag="$(printf 'step_%06d' "${step}")"
  report="${GATE_ROOT}/${tag}/loss.json"
  log="${GATE_ROOT}/logs/${tag}.log"
  checkpoint="${ARM_ROOT}/checkpoints/weights/${tag}.pt"
  mkdir -p "$(dirname "${report}")"
  if [[ -s "${report}" ]]; then
    echo "[robotwin-loss-gate] reuse ${tag}: ${report}"
    return 0
  fi
  echo "[robotwin-loss-gate] start ${tag} gpu=${gpu_id}"
  env \
    -u RANK -u WORLD_SIZE -u LOCAL_RANK -u LOCAL_WORLD_SIZE \
    -u GROUP_RANK -u ROLE_RANK -u ROLE_WORLD_SIZE \
    -u MASTER_ADDR -u MASTER_PORT \
    -u TORCHELASTIC_RUN_ID -u TORCHELASTIC_RESTART_COUNT \
    -u TORCHELASTIC_MAX_RESTARTS -u TORCHELASTIC_ERROR_FILE \
    -u PMI_RANK -u PMI_SIZE -u PMI_LOCAL_RANK \
    -u OMPI_COMM_WORLD_RANK -u OMPI_COMM_WORLD_SIZE \
    -u OMPI_COMM_WORLD_LOCAL_RANK -u OMPI_COMM_WORLD_LOCAL_SIZE \
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    "${PYTHON_BIN}" scripts/analysis/evaluate_fixed_heldout_training_loss.py \
      --config "${CONFIG}" \
      --checkpoint "${checkpoint}" \
      --checkpoint-step "${step}" \
      --output "${report}" \
      --dataset-stats "${DATASET_STATS}" \
      --mask-sidecar-dir "${MASK_ROOT}" \
      --geometry-sidecar-dir "${GEOMETRY_ROOT}" \
      --num-samples 128 \
      --batch-size 4 \
      --noise-repeats 3 \
      --seed 42 \
      --device cuda:0 \
      >"${log}" 2>&1
  [[ -s "${report}" ]] || fail "${tag} returned without loss report"
  echo "[robotwin-loss-gate] complete ${tag}"
}

wait_batch() {
  local failed=0 pid
  for pid in "$@"; do
    if ! wait "${pid}"; then failed=1; fi
  done
  (( failed == 0 )) || fail "one or more fixed-loss workers failed"
}

pids=()
slot=0
for step in "${STEPS[@]}"; do
  run_one "${step}" "${GPU_IDS[slot]}" &
  pids+=("$!")
  slot=$((slot + 1))
  if (( slot == NUM_GPUS )); then
    wait_batch "${pids[@]}"
    pids=()
    slot=0
  fi
done
if (( ${#pids[@]} > 0 )); then wait_batch "${pids[@]}"; fi

"${PYTHON_BIN}" scripts/analysis/summarize_robotwin_geoeffect_checkpoint_gate.py \
  --protocol "${PROTOCOL}" \
  --loss-root "${GATE_ROOT}" \
  --endpoint-summary "${ENDPOINT_SUMMARY}" \
  --output-json "${GATE_ROOT}/summary.json" \
  --output-csv "${GATE_ROOT}/metrics.csv" \
  --output-md "${GATE_ROOT}/SUMMARY.md" \
  >"${GATE_ROOT}/logs/summarize.log" 2>&1

echo "[robotwin-loss-gate:done] summary=${GATE_ROOT}/summary.json"
