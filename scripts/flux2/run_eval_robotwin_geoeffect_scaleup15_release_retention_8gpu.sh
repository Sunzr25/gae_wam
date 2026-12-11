#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${ROBOTWIN_RELEASE_RETENTION_PREFLIGHT_ONLY:-false}"
SEED=42
EPISODES=20

PROTOCOL="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/resolved_training_protocol.json"
ADDENDUM="${REPO_ROOT}/configs/eval/robotwin_geoeffect_scaleup15_release_retention_v1.json"
RUN_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
ADAPTED_RUN="${RUN_ROOT}/imagewam"
ADAPTED_CHECKPOINT="${ADAPTED_RUN}/checkpoints/weights/step_002345.pt"
RELEASE_CHECKPOINT="/data/user/gae_wam/ImageWAM/checkpoints/imagewam_release/robotwin/flux2_klein_4b/model.pt"

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
FLUX2_QWEN3_MODEL_SPEC="/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"

CLEAN_SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/protocol_prep/clean_seed_manifest/robotwin_expert_eval_seeds_v1.json"
RANDOM_SEED_MANIFEST="${RUN_ROOT}/frozen_seed_manifests/random_demo_randomized_v1/robotwin_expert_eval_seeds_v1.json"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_scaleup15_robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
EVAL_ROOT="${RUN_ROOT}/release_retention_eval_v1"
THREEWAY_COMPARISON="${RUN_ROOT}/threeway_clean_random_comparison.json"
OUTPUT="${RUN_ROOT}/imagewam_release_retention_comparison.json"

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"

fail() {
  echo "[release-retention:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "ROBOTWIN_RELEASE_RETENTION_PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "release-retention evaluation requires NUM_GPUS=8"
[[ "${#TASKS[@]}" -eq 15 ]] || fail "expected exactly 15 tasks"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" "${ADDENDUM}" "${RELEASE_CHECKPOINT}" \
  "${DATASET_STATS}" "${CLEAN_SEED_MANIFEST}" "${RANDOM_SEED_MANIFEST}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source"

"${PYTHON_BIN}" - "${PROTOCOL}" "${ADDENDUM}" "${RELEASE_CHECKPOINT}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

protocol_path, addendum_path, checkpoint_path = map(Path, sys.argv[1:])
protocol = json.loads(protocol_path.read_text())
addendum = json.loads(addendum_path.read_text())
assert protocol["format"] == "robotwin_geoeffect_scaleup15_threeway_epoch5_resolved_v2"
assert addendum["format"] == "robotwin_geoeffect_scaleup15_release_retention_v1"
assert addendum["status"] == "preregistered_before_release_control_evaluation"
assert len(protocol["dataset"]["task_names"]) == 15
assert int(protocol["evaluation"]["episodes_per_task"]) == 20
digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
assert digest == addendum["control"]["checkpoint_sha256"]
PY

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[release-retention:preflight] PASS"
  exit 0
fi

[[ -s "${ADAPTED_CHECKPOINT}" ]] || fail "missing adapted ImageWAM checkpoint"
[[ -s "${THREEWAY_COMPARISON}" ]] || fail "parent three-way evaluation has not completed"
mkdir -p "${EVAL_ROOT}/logs" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.release-retention.lock"
flock -n "${LOCK_FD}" || fail "another release-retention evaluation is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1

eval_complete() {
  local output_dir="$1"
  local phase="$2"
  [[ -s "${output_dir}/summary.json" && ! -s "${output_dir}/failed_tasks.txt" ]] || return 1
  local task states
  for task in "${TASKS[@]}"; do
    states="${output_dir}/${task}/episode_end_states.jsonl"
    [[ -s "${states}" && "$(wc -l <"${states}")" -eq "${EPISODES}" ]] || return 1
  done
  "${PYTHON_BIN}" - "${output_dir}/summary.json" "${phase}" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
assert value["phases"] == [sys.argv[2]]
assert len(value["per_task"]) == 15
PY
}

run_phase() {
  local phase="$1"
  local manifest="$2"
  local name="closed_loop_imagewam_release_${phase}_v1"
  local output_dir="${RESULT_ROOT}/${name}"
  local log="${EVAL_ROOT}/logs/${name}.log"
  if eval_complete "${output_dir}" "${phase}"; then
    echo "[release-retention] reuse phase=${phase}"
    return 0
  fi
  if [[ -d "${output_dir}" ]]; then
    local archived="${RUN_ROOT}/failed_attempts/release_retention_${phase}/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$(dirname "${archived}")"
    mv "${output_dir}" "${archived}"
  fi
  echo "[release-retention] evaluate untouched release phase=${phase}, episodes=300"
  env \
    TASK=robotwin_flux2_klein_4b_matched_clean_imagewam USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${RELEASE_CHECKPOINT}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=8 MAX_TASKS_PER_GPU=1 PHASES="[${phase}]" EVAL_NUM_EPISODES="${EPISODES}" \
    ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=[0,1,2,3,4,5,6,7]" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_ROOT}/${name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${manifest}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  eval_complete "${output_dir}" "${phase}" || fail "incomplete phase=${phase}; inspect ${log}"
}

run_phase clean "${CLEAN_SEED_MANIFEST}"
run_phase random "${RANDOM_SEED_MANIFEST}"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_scaleup15_release_retention.py \
  --protocol "${PROTOCOL}" \
  --addendum "${ADDENDUM}" \
  --release-checkpoint "${RELEASE_CHECKPOINT}" \
  --clean-seed-manifest "${CLEAN_SEED_MANIFEST}" \
  --random-seed-manifest "${RANDOM_SEED_MANIFEST}" \
  --release-clean "${RESULT_ROOT}/closed_loop_imagewam_release_clean_v1/summary.json" \
  --adapted-clean "${RESULT_ROOT}/closed_loop_imagewam_clean_epoch5_v1/summary.json" \
  --release-random "${RESULT_ROOT}/closed_loop_imagewam_release_random_v1/summary.json" \
  --adapted-random "${RESULT_ROOT}/closed_loop_imagewam_random_epoch5_v1/summary.json" \
  --output "${OUTPUT}" \
  >"${EVAL_ROOT}/logs/comparison.log"

echo "[release-retention:done] comparison=${OUTPUT}"
