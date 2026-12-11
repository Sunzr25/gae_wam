#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
RUN_ID="${ROBOTWIN_REPAIR_RUN_ID:-robotwin-geoeffect-threeway-s30000-seed42-r1}"
OUTPUT_ROOT="${ROBOTWIN_REPAIR_OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_long}"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
PARENT_PROTOCOL="${ROBOTWIN_REPAIR_PARENT_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_threeway_checkpoint2500_v1.json}"
REPAIR_PROTOCOL="${ROBOTWIN_REPAIR_PROTOCOL:-${REPO_ROOT}/configs/eval/robotwin_geoeffect_checkpoint2500_paired_seed_repair_v1.json}"
REPAIR_ID="${ROBOTWIN_REPAIR_ID:-paired_seed_repair_v1_r1}"
REPAIR_ROOT="${RUN_ROOT}/${REPAIR_ID}"
SEED_ROOT="${REPAIR_ROOT}/seed_manifest"
SEED_MANIFEST="${SEED_ROOT}/robotwin_expert_eval_seeds_v1.json"
CHECKPOINT_STEP=2500
STEP_TAG="$(printf 'step_%06d' "${CHECKPOINT_STEP}")"
IMAGE_RUN="${RUN_ROOT}/imagewam"
GEOEFFECT_RUN="${RUN_ROOT}/geoeffect_imagewam"
RESULT_TAG="robotwin_geoeffect_long_${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${RESULT_TAG}"
IMAGE_RESULT_NAME="closed_loop_imagewam_${REPAIR_ID}"
GEOEFFECT_RESULT_NAME="closed_loop_geoeffect_imagewam_${REPAIR_ID}"
IMAGE_SUMMARY="${RESULT_ROOT}/${IMAGE_RESULT_NAME}/summary.json"
GEOEFFECT_SUMMARY="${RESULT_ROOT}/${GEOEFFECT_RESULT_NAME}/summary.json"
COMPARISON="${RUN_ROOT}/imagewam_vs_geoeffect_checkpoint2500_comparison_${REPAIR_ID}.json"

ROBOTWIN_DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${ROBOTWIN_DATA_ROOT}/imagewam_prepared}"
DATASET_STATS="${DATASET_STATS:-${PREP_ROOT}/dataset_stats_clean.json}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
ROBOTWIN_VENDOR_ROOT="${ROBOTWIN_VENDOR_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"
EPISODES=20
CANDIDATE_START=4400000
MAX_CANDIDATES=400
TASKS=(adjust_bottle beat_block_hammer handover_block open_microwave scan_object)

fail() {
  echo "[paired-seed-repair:error] $*" >&2
  exit 2
}

[[ "${NUM_GPUS}" -eq 8 ]] || fail "paired repair requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH
for path in \
  "${PARENT_PROTOCOL}" \
  "${REPAIR_PROTOCOL}" \
  "${DATASET_STATS}" \
  "${IMAGE_RUN}/config.yaml" \
  "${GEOEFFECT_RUN}/config.yaml" \
  "${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${GEOEFFECT_RUN}/checkpoints/weights/${STEP_TAG}.pt" \
  "${IMAGE_RUN}/editing_audit/none.json" \
  "${GEOEFFECT_RUN}/editing_audit/none.json"; do
  [[ -s "${path}" ]] || fail "missing repair input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

mkdir -p "${REPAIR_ROOT}/logs" "${SEED_ROOT}" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.paired-seed-repair.lock"
flock -n "${LOCK_FD}" || fail "another paired-seed repair is active"

if [[ -s "${COMPARISON}" ]]; then
  echo "[paired-seed-repair:done] reuse completed comparison=${COMPARISON}"
  exit 0
fi

AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 50 * 1024 * 1024 )) \
  || fail "paired repair requires at least 50 GiB free"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "repair requires eight visible GPUs"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA drivers are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${REPAIR_ROOT}/logs/vulkan_runtime.json"
  export LD_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export VK_ICD_FILENAMES="${VULKAN_RUNTIME_DIR}/nvidia_icd.json"
  export __EGL_VENDOR_LIBRARY_FILENAMES="${VULKAN_RUNTIME_DIR}/10_nvidia.json"
  export SAPIEN_VULKAN_LIBRARY_PATH="${VULKAN_RUNTIME_DIR}/lib/libvulkan.so.1"
fi

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${REPAIR_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

seed_shard_is_complete() {
  local shard="$1"
  local expected_task="$2"
  "${PYTHON_BIN}" - "${shard}" "${expected_task}" "${EPISODES}" \
    "${CANDIDATE_START}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected_task = sys.argv[2]
expected_episodes = int(sys.argv[3])
expected_candidate_start = int(sys.argv[4])
value = json.loads(path.read_text(encoding="utf-8"))
assert value["format"] == "robotwin_expert_eval_seed_shard_v1"
assert value["status"] == "complete"
assert value["task_name"] == expected_task
assert value["task_config"] == "demo_clean"
assert value["episodes_per_task"] == expected_episodes
assert value["candidate_start"] == expected_candidate_start
assert value["instruction_seed"] == 42
assert value["selection_method"] == "official_expert_play_once"
assert value["policy_checkpoint"] is None
rows = value["accepted"]
assert len(rows) == expected_episodes
assert len({int(row["seed"]) for row in rows}) == expected_episodes
PY
}

if [[ ! -s "${SEED_MANIFEST}" ]]; then
  echo "[paired-seed-repair] selecting fresh policy-independent expert seeds"
  selector_pids=()
  selector_tasks=()
  for index in "${!TASKS[@]}"; do
    task="${TASKS[$index]}"
    shard="${SEED_ROOT}/${task}.json"
    log="${REPAIR_ROOT}/logs/seed_select_${task}.log"
    if [[ -s "${shard}" ]]; then
      seed_shard_is_complete "${shard}" "${task}" \
        || fail "seed shard is incomplete or incompatible: ${shard}; preserve it and use a new ROBOTWIN_REPAIR_ID"
      echo "[paired-seed-repair] reuse complete seed shard task=${task} path=${shard}"
      continue
    fi
    env CUDA_VISIBLE_DEVICES="${GPU_IDS[$index]}" \
      "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py select \
        --robotwin-root "${ROBOTWIN_VENDOR_ROOT}" \
        --task-name "${task}" \
        --task-config demo_clean \
        --episodes "${EPISODES}" \
        --candidate-start "${CANDIDATE_START}" \
        --max-candidates "${MAX_CANDIDATES}" \
        --instruction-seed 42 \
        --output "${shard}" \
        >"${log}" 2>&1 &
    selector_pids+=("$!")
    selector_tasks+=("${task}")
  done
  selector_failed=0
  for index in "${!selector_pids[@]}"; do
    if ! wait "${selector_pids[$index]}"; then
      selector_failed=1
      task="${selector_tasks[$index]}"
      echo "[paired-seed-repair:error] seed selection failed task=${task}" >&2
      tail -n 120 "${REPAIR_ROOT}/logs/seed_select_${task}.log" >&2 || true
    fi
  done
  (( selector_failed == 0 )) || fail "one or more expert seed selectors failed"

  merge_args=()
  for task in "${TASKS[@]}"; do
    merge_args+=(--shard "${SEED_ROOT}/${task}.json" --expected-task "${task}")
  done
  "${PYTHON_BIN}" scripts/analysis/build_robotwin_expert_seed_manifest.py merge \
    "${merge_args[@]}" \
    --task-config demo_clean \
    --episodes "${EPISODES}" \
    --instruction-seed 42 \
    --output "${SEED_MANIFEST}" \
    >"${REPAIR_ROOT}/logs/seed_manifest_merge.log" 2>&1
fi

"${PYTHON_BIN}" - "${SEED_MANIFEST}" "${REPAIR_PROTOCOL}" \
  >"${REPAIR_ROOT}/logs/seed_manifest_preflight.log" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_path = Path(sys.argv[1]).resolve()
protocol_path = Path(sys.argv[2]).resolve()
manifest = json.loads(manifest_path.read_text())
protocol = json.loads(protocol_path.read_text())
assert manifest["format"] == "robotwin_expert_eval_seed_manifest_v1"
assert manifest["status"] == "frozen"
assert manifest["selection_reads_policy_outputs"] is False
assert manifest["task_order"] == protocol["seed_selection"]["tasks"]
assert manifest["episodes_per_task"] == protocol["seed_selection"]["episodes_per_task"]
for task in manifest["task_order"]:
    rows = manifest["tasks"][task]["accepted"]
    assert len(rows) == manifest["episodes_per_task"]
    assert len({int(row["seed"]) for row in rows}) == len(rows)
print(json.dumps({
    "status": "PASS",
    "manifest": str(manifest_path),
    "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    "tasks": len(manifest["task_order"]),
    "episodes": sum(len(manifest["tasks"][task]["accepted"]) for task in manifest["task_order"]),
}, indent=2))
PY

run_closed_loop() {
  local label="$1"
  local task_config="$2"
  local run_dir="$3"
  local gpu_ids="$4"
  local output_name="$5"
  shift 5
  local summary="${RESULT_ROOT}/${output_name}/summary.json"
  local output_dir="${RESULT_ROOT}/${output_name}"
  local failed_tasks="${output_dir}/failed_tasks.txt"
  local log="${REPAIR_ROOT}/logs/${output_name}.log"
  if [[ -s "${summary}" ]]; then
    [[ ! -s "${failed_tasks}" ]] \
      || fail "closed-loop summary has failed tasks: ${failed_tasks}"
    for task in "${TASKS[@]}"; do
      local states="${output_dir}/${task}/episode_end_states.jsonl"
      [[ -s "${states}" ]] || fail "missing fixed-seed episode states: ${states}"
      [[ "$(wc -l <"${states}")" -eq "${EPISODES}" ]] \
        || fail "fixed-seed episode count mismatch: ${states}"
    done
    echo "[paired-seed-repair] reuse closed loop ${label}: ${summary}"
    return 0
  fi
  if [[ -d "${output_dir}" ]] && find "${output_dir}" -mindepth 1 -print -quit | grep -q .; then
    fail "partial output exists without summary: ${output_dir}; use a new ROBOTWIN_REPAIR_ID"
  fi
  env \
    TASK="${task_config}" \
    USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${run_dir}/checkpoints/weights/${STEP_TAG}.pt" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=4 \
    MAX_TASKS_PER_GPU=1 \
    PHASES='[clean]' \
    EVAL_NUM_EPISODES="${EPISODES}" \
    ACTION_HORIZON=16 \
    REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_ids}" \
      "EVALUATION.task_name='adjust_bottle,beat_block_hammer,handover_block,open_microwave,scan_object'" \
      "EVALUATION.output_dir=${REPAIR_ROOT}/${output_name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${SEED_MANIFEST}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=42" \
      "$@" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  [[ -s "${summary}" ]] || fail "closed loop returned without ${summary}"
}

echo "[paired-seed-repair] replaying exact frozen seeds for both arms"
run_closed_loop imagewam \
  robotwin_flux2_klein_4b_matched_clean_imagewam "${IMAGE_RUN}" \
  "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]}]" \
  "${IMAGE_RESULT_NAME}" & image_pid=$!
run_closed_loop geoeffect_imagewam \
  robotwin_flux2_klein_4b_mask_geoeffect_clean_imagewam "${GEOEFFECT_RUN}" \
  "[${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
  "${GEOEFFECT_RESULT_NAME}" \
  "model.geometric_effect.enabled=false" & geoeffect_pid=$!
closed_loop_failed=0
if ! wait "${image_pid}"; then closed_loop_failed=1; fi
if ! wait "${geoeffect_pid}"; then closed_loop_failed=1; fi
(( closed_loop_failed == 0 )) || fail "one or more paired closed-loop arms failed"

"${PYTHON_BIN}" scripts/analysis/compare_robotwin_geoeffect_image_dual.py \
  --protocol "${PARENT_PROTOCOL}" \
  --repair-protocol "${REPAIR_PROTOCOL}" \
  --seed-manifest "${SEED_MANIFEST}" \
  --imagewam-endpoint "${IMAGE_RUN}/editing_audit/none.json" \
  --geoeffect-endpoint "${GEOEFFECT_RUN}/editing_audit/none.json" \
  --imagewam-summary "${IMAGE_SUMMARY}" \
  --geoeffect-summary "${GEOEFFECT_SUMMARY}" \
  --output "${COMPARISON}" \
  >"${REPAIR_ROOT}/logs/comparison.log"

echo "[paired-seed-repair:done] manifest=${SEED_MANIFEST}"
echo "[paired-seed-repair:done] comparison=${COMPARISON}"
