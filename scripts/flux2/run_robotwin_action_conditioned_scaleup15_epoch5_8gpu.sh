#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."


NUM_GPUS="${NUM_GPUS:-8}"
MODE="${ACTION_CONDITIONED_MODE:-train_and_eval}"
PREFLIGHT_ONLY="${ACTION_CONDITIONED_PREFLIGHT_ONLY:-false}"
SEED=42
STEP=2345
SAVE_EVERY=469
WARMUP_STEPS=117
EPISODES=20

TASK_CONFIG="robotwin_flux2_klein_4b_action_conditioned_clean_imagewam"
PROTOCOL="${REPO_ROOT}/artifacts/robotwin_geoeffect/scaleup15_fallback_resolution_v2/resolved_training_protocol.json"
ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
DATASET_ROOT="${ROBOTWIN_DATA_ROOT}/robotwin_unified"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
DATASET_STATS="${PREP_ROOT}/dataset_stats_clean.json"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_PROMPT_MANIFEST="${PREP_ROOT}/qwen_prompts_clean_len512.json"

MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
BASE_CHECKPOINT="${MODEL_ROOT}/imagewam_release/robotwin/flux2_klein_4b/model.pt"
ACTION_INIT="${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt"
FLUX2_QWEN3_MODEL_SPEC="${MODEL_ROOT}/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
ZERO_STAGE="${ZERO_STAGE:-1}"

PARENT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
BASELINE_RUN="${PARENT_ROOT}/imagewam"
BASELINE_CONFIG="${BASELINE_RUN}/config.yaml"
BASELINE_CHECKPOINT="${BASELINE_RUN}/checkpoints/weights/step_002345.pt"
CLEAN_SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/protocol_prep/clean_seed_manifest/robotwin_expert_eval_seeds_v1.json"
RANDOM_SEED_MANIFEST="${PARENT_ROOT}/frozen_seed_manifests/random_demo_randomized_v1/robotwin_expert_eval_seeds_v1.json"

RUN_ID="robotwin-action-conditioned-scaleup15-resolved-epoch5-seed42-r1"
OUTPUT_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_action_conditioned_scaleup15_v1"
RUN_ROOT="${OUTPUT_ROOT}/${RUN_ID}"
ARM_RUN="${RUN_ROOT}/action_conditioned_imagewam"
STEP_TAG="$(printf 'step_%06d' "${STEP}")"
CHECKPOINT="${ARM_RUN}/checkpoints/weights/${STEP_TAG}.pt"
RESULT_TAG="robotwin_action_conditioned_scaleup15_v1_${RUN_ID}"
RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/${RESULT_TAG}"
EVAL_LOG_ROOT="${RUN_ROOT}/closed_loop_eval_v1"
COMPARISON="${RUN_ROOT}/action_conditioned_vs_imagewam_clean_random.json"

BASELINE_RESULT_ROOT="${REPO_ROOT}/evaluate_results/robotwin/robotwin_geoeffect_scaleup15_robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1"
BASELINE_CLEAN="${BASELINE_RESULT_ROOT}/closed_loop_imagewam_clean_epoch5_v1/summary.json"
BASELINE_RANDOM="${BASELINE_RESULT_ROOT}/closed_loop_imagewam_random_epoch5_v1/summary.json"
CANDIDATE_CLEAN="${RESULT_ROOT}/closed_loop_action_conditioned_imagewam_clean_epoch5_v1/summary.json"
CANDIDATE_RANDOM="${RESULT_ROOT}/closed_loop_action_conditioned_imagewam_random_epoch5_v1/summary.json"

TASK_INDICES=(0 1 3 6 8 17 19 25 26 28 35 37 41 44 46)
TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"
TASK_INDEX_CSV="$(IFS=,; echo "${TASK_INDICES[*]}")"

fail() {
  echo "[action-conditioned:error] $*" >&2
  exit 2
}

case "${MODE}" in train_and_eval|train_only|eval_only) ;; *) fail "ACTION_CONDITIONED_MODE must be train_and_eval, train_only, or eval_only" ;; esac
case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "ACTION_CONDITIONED_PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "the fixed comparison requires NUM_GPUS=8"
[[ "${#TASKS[@]}" -eq 15 ]] || fail "expected exactly 15 tasks"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${PROTOCOL}" "${DATASET_ROOT}/meta/info.json" "${DATASET_STATS}" \
  "${QWEN_PROMPT_MANIFEST}" "${BASE_CHECKPOINT}" "${ACTION_INIT}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" "${BASELINE_CONFIG}" \
  "${CLEAN_SEED_MANIFEST}" "${RANDOM_SEED_MANIFEST}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

mkdir -p "${RUN_ROOT}/logs" "${ARM_RUN}" "${EVAL_LOG_ROOT}/logs" "${RESULT_ROOT}"
exec {LOCK_FD}>"${RUN_ROOT}/.action-conditioned-scaleup15.lock"
flock -n "${LOCK_FD}" || fail "another action-conditioned pipeline is active"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export IMAGEWAM_MEM_TRIM_EVERY="${IMAGEWAM_MEM_TRIM_EVERY:-50}"
export IMAGEWAM_MEM_TRIM_GC="${IMAGEWAM_MEM_TRIM_GC:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export IMAGEWAM_WARP_CACHE_ROOT="${ACTION_CONDITIONED_WARP_CACHE_ROOT:-/tmp/imagewam-warp-cache-action-conditioned-scaleup15-v1}"

FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-$(command -v ffmpeg || true)}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
[[ -x "${FFMPEG_BIN}" ]] || fail "ffmpeg is unavailable: ${FFMPEG_BIN}"
if [[ "$(basename "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="/tmp/imagewam-action-conditioned-ffmpeg-bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"
"${FFMPEG_BIN}" -version >/dev/null 2>&1 || fail "ffmpeg version probe failed"

"${PYTHON_BIN}" - <<'PY'
import lerobot
print(f"[action-conditioned:preflight] lerobot={lerobot.__file__}")
PY

COMMON_OVERRIDES=(
  "model.flux2_src_path=${FLUX2_SRC}"
  "model.flux2_model_path=${FLUX2_MODEL_PATH}"
  "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
  "model.qwen3_model_spec=${FLUX2_QWEN3_MODEL_SPEC}"
  "model.action_dit_pretrained_path=${ACTION_INIT}"
  "data.train.dataset_dirs=[${DATASET_ROOT}]"
  "data.val.dataset_dirs=[${DATASET_ROOT}]"
  "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
  "data.train.qwen_context_len=512"
  "data.val.qwen_context_len=512"
  "data.train.pretrained_norm_stats=${DATASET_STATS}"
  "data.val.pretrained_norm_stats=${DATASET_STATS}"
  "data.train.lerobot_v3_index_cache=null"
  "data.val.lerobot_v3_index_cache=null"
  "++data.train.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDEX_CSV}]}"
  "++data.val.episode_index_filter={mode:periodic_task_prefix,period:550,keep_first:50,task_indices:[${TASK_INDEX_CSV}]}"
  "data.train.val_set_proportion=0.1"
  "data.val.val_set_proportion=0.1"
  "++data.train.val_split_level=episode"
  "++data.val.val_split_level=episode"
  "data.train.video_augmentation.random_resized_crop=null"
  "data.train.video_augmentation.rotate=null"
  "batch_size=6"
  "gradient_accumulation_steps=8"
  "learning_rate=5.0e-5"
  "action_learning_rate=5.0e-5"
  "video_learning_rate=1.0e-5"
  "proprio_learning_rate=5.0e-5"
  "lr_scheduler_type=cosine"
  "warmup_steps=${WARMUP_STEPS}"
  "max_steps=${STEP}"
  "stop_after_steps=null"
  "num_epochs=5"
  "save_every=${SAVE_EVERY}"
  "eval_every=0"
  "keep_latest_state_only=true"
  "save_training_state=true"
  "log_every=10"
  "log_window_aggregation_enabled=true"
  "rank_timer_every=50"
  "seed=${SEED}"
  "wandb.enabled=false"
  "tensorboard.enabled=false"
)

PREFLIGHT_CONFIG="${RUN_ROOT}/action_conditioned.preflight.yaml"
"${PYTHON_BIN}" scripts/train.py --cfg job --resolve \
  "task=${TASK_CONFIG}" "${COMMON_OVERRIDES[@]}" \
  "resume=${BASE_CHECKPOINT}" "output_dir=${ARM_RUN}" \
  "wandb.name=${RUN_ID}-action-conditioned" >"${PREFLIGHT_CONFIG}"

"${PYTHON_BIN}" - "${BASELINE_CONFIG}" "${PREFLIGHT_CONFIG}" \
  "${PROTOCOL}" "${RUN_ROOT}/training_contract_preflight.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import yaml

baseline_path, candidate_path, protocol_path, output_path = map(Path, sys.argv[1:])
baseline = yaml.safe_load(baseline_path.read_text(encoding="utf-8"))
candidate = yaml.safe_load(candidate_path.read_text(encoding="utf-8"))

scalar_keys = (
    "batch_size", "gradient_accumulation_steps", "learning_rate",
    "action_learning_rate", "video_learning_rate", "proprio_learning_rate",
    "lr_scheduler_type", "warmup_steps", "max_steps", "num_epochs",
    "save_every", "eval_every", "keep_latest_state_only",
    "save_training_state", "seed", "resume",
)
drift = {key: (baseline.get(key), candidate.get(key)) for key in scalar_keys
         if baseline.get(key) != candidate.get(key)}
for split in ("train", "val"):
    for key in (
        "dataset_dirs", "qwen_text_cache_dir", "qwen_context_len",
        "pretrained_norm_stats", "episode_index_filter", "val_set_proportion",
        "val_split_level",
    ):
        left = baseline["data"][split].get(key)
        right = candidate["data"][split].get(key)
        if left != right:
            drift[f"data.{split}.{key}"] = (left, right)
for key in ("random_resized_crop", "rotate"):
    left = baseline["data"]["train"]["video_augmentation"].get(key)
    right = candidate["data"]["train"]["video_augmentation"].get(key)
    if left != right:
        drift[f"data.train.video_augmentation.{key}"] = (left, right)
for key in (
    "flux2_src_path", "flux2_model_path", "ae_model_path", "qwen3_model_spec",
    "action_dit_pretrained_path", "variant", "proprio_dim",
):
    left = baseline["model"].get(key)
    right = candidate["model"].get(key)
    if left != right:
        drift[f"model.{key}"] = (left, right)
if drift:
    raise RuntimeError(f"Matched ImageWAM training contract drift: {drift}")

expected = {
    "enabled": True,
    "architecture_version": "clean_action_kv_v1",
    "clean_action_timestep": 0.0,
}
actual = candidate["model"].get("action_conditioned_edit")
if actual != expected:
    raise RuntimeError(f"Action-conditioning contract drift: {actual}")
if baseline["model"].get("action_conditioned_edit", {}).get("enabled", False):
    raise RuntimeError("Baseline unexpectedly enables clean-action conditioning")
if candidate["model"].get("mask_enabled", False):
    raise RuntimeError("Candidate must not enable mask supervision")
for key in ("target_module", "geometry_alignment", "cross_view_fusion", "geometric_effect"):
    if candidate["model"].get(key, {}).get("enabled", False):
        raise RuntimeError(f"Candidate must not enable {key}")

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

report = {
    "format": "robotwin_action_conditioned_training_contract_v1",
    "status": "PASS",
    "comparison": "action_conditioned_imagewam_minus_matched_imagewam",
    "claim_boundary": "clean-action conditioning only; no robot self-mask",
    "matched_scalar_keys": list(scalar_keys),
    "protocol": {"path": str(protocol_path.resolve()), "sha256": sha256(protocol_path)},
    "baseline_config": {"path": str(baseline_path.resolve()), "sha256": sha256(baseline_path)},
    "candidate_config": {"path": str(candidate_path.resolve()), "sha256": sha256(candidate_path)},
    "action_conditioned_edit": expected,
}
output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2))
PY

"${PYTHON_BIN}" scripts/flux2/validate_qwen3_cache.py \
  --cache-dir "${QWEN_CACHE_DIR}" --prompt-manifest "${QWEN_PROMPT_MANIFEST}" \
  --context-len 512 --hidden-dim 7680 --validate-payloads 16 \
  >"${RUN_ROOT}/logs/qwen_cache_audit.json"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  echo "[action-conditioned:preflight] PASS"
  exit 0
fi

if [[ "${MODE}" != "eval_only" ]]; then
  AVAILABLE_KIB="$(df -Pk "${RUN_ROOT}" | awk 'NR==2 {print $4}')"
  [[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
  (( AVAILABLE_KIB >= 100 * 1024 * 1024 )) \
    || fail "training requires at least 100 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"
fi

latest_resume() {
  local latest=""
  if [[ -d "${ARM_RUN}/checkpoints/state" ]]; then
    latest="$(find "${ARM_RUN}/checkpoints/state" -mindepth 1 -maxdepth 1 \
      -type d -name 'step_*' -printf '%f\n' | sort | tail -n 1 || true)"
  fi
  if [[ -z "${latest}" ]]; then
    echo "${BASE_CHECKPOINT}"
    return
  fi
  local step_value="${latest#step_}"
  step_value="$((10#${step_value}))"
  (( step_value < STEP )) || fail "incomplete final checkpoint with terminal state ${latest}"
  local state_dir="${ARM_RUN}/checkpoints/state/${latest}"
  [[ -s "${state_dir}/trainer_state.json" && -s "${state_dir}/scheduler.bin" ]] \
    || fail "latest state is incomplete: ${state_dir}"
  "${PYTHON_BIN}" - "${state_dir}/trainer_state.json" "${step_value}" <<'PY'
import json, sys
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert int(value["global_step"]) == int(sys.argv[2]), value
PY
  echo "${state_dir}"
}

if [[ "${MODE}" != "eval_only" && ! -s "${CHECKPOINT}" ]]; then
  RESUME_PATH="$(latest_resume)"
  TRAIN_LOG="${RUN_ROOT}/logs/train_action_conditioned.log"
  echo "[action-conditioned] train resume=${RESUME_PATH} target_step=${STEP}"
  (
    TASK="${TASK_CONFIG}" ZERO_STAGE="${ZERO_STAGE}" \
      bash scripts/flux2/train_flux2_klein_imagewam.sh "${NUM_GPUS}" \
        "${COMMON_OVERRIDES[@]}" "resume=${RESUME_PATH}" \
        "output_dir=${ARM_RUN}" \
        "wandb.name=${RUN_ID}-action-conditioned"
  ) >>"${TRAIN_LOG}" 2>&1 &
  TRAIN_PID=$!
  while kill -0 "${TRAIN_PID}" 2>/dev/null; do
    sleep 60
    PROGRESS="$(grep -oE "step=[0-9]+/${STEP}" "${TRAIN_LOG}" | tail -n 1 || true)"
    echo "[action-conditioned:heartbeat] $(date -u +%Y-%m-%dT%H:%M:%SZ) ${PROGRESS:-initializing}"
  done
  STATUS=0
  wait "${TRAIN_PID}" || STATUS=$?
  if (( STATUS != 0 )); then
    tail -n 220 "${TRAIN_LOG}" >&2 || true
    fail "training exited status=${STATUS}; inspect ${TRAIN_LOG}"
  fi
fi

[[ -s "${CHECKPOINT}" ]] || fail "missing final checkpoint: ${CHECKPOINT}"
[[ -s "${ARM_RUN}/config.yaml" ]] || fail "missing final training config"
if [[ "${MODE}" == "train_only" ]]; then
  echo "[action-conditioned:done] training complete checkpoint=${CHECKPOINT}"
  exit 0
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required for evaluation"
GPU_CSV="$(IFS=,; echo "${GPU_IDS[*]:0:8}")"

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
from pathlib import Path
value = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert value["phases"] == [sys.argv[2]]
assert len(value["per_task"]) == 15
PY
}

run_phase() {
  local phase="$1"
  local seed_manifest="$2"
  local output_name="closed_loop_action_conditioned_imagewam_${phase}_epoch5_v1"
  local output_dir="${RESULT_ROOT}/${output_name}"
  local log="${EVAL_LOG_ROOT}/logs/${output_name}.log"
  if eval_complete "${output_dir}" "${phase}"; then
    echo "[action-conditioned] reuse complete evaluation phase=${phase}"
    return
  fi
  [[ ! -e "${output_dir}" ]] \
    || fail "partial evaluation exists; preserve and inspect before retry: ${output_dir}"
  echo "[action-conditioned] evaluate phase=${phase} exact_episodes=$((15 * EPISODES))"
  env TASK="${TASK_CONFIG}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${CHECKPOINT}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" \
    FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC}" \
    NUM_GPUS=8 MAX_TASKS_PER_GPU=1 PHASES="[${phase}]" \
    EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=[${GPU_CSV}]" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_LOG_ROOT}/${output_name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${seed_manifest}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1
  eval_complete "${output_dir}" "${phase}" \
    || fail "incomplete evaluation phase=${phase}; inspect ${log}"
}

run_phase clean "${CLEAN_SEED_MANIFEST}"
run_phase random "${RANDOM_SEED_MANIFEST}"

if [[ -s "${BASELINE_CHECKPOINT}" && -s "${BASELINE_CLEAN}" && -s "${BASELINE_RANDOM}" ]]; then
  "${PYTHON_BIN}" scripts/analysis/compare_robotwin_action_conditioned_imagewam.py \
    --protocol "${PROTOCOL}" --candidate-config "${ARM_RUN}/config.yaml" \
    --baseline-checkpoint "${BASELINE_CHECKPOINT}" \
    --candidate-checkpoint "${CHECKPOINT}" \
    --clean-seed-manifest "${CLEAN_SEED_MANIFEST}" \
    --random-seed-manifest "${RANDOM_SEED_MANIFEST}" \
    --baseline-clean "${BASELINE_CLEAN}" --candidate-clean "${CANDIDATE_CLEAN}" \
    --baseline-random "${BASELINE_RANDOM}" --candidate-random "${CANDIDATE_RANDOM}" \
    --output "${COMPARISON}" >"${RUN_ROOT}/logs/paired_comparison.log"
  echo "[action-conditioned:done] comparison=${COMPARISON}"
else
  echo "[action-conditioned:done] candidate eval complete; matched ImageWAM result is pending"
  echo "[action-conditioned:pending] baseline_checkpoint=${BASELINE_CHECKPOINT}"
fi
echo "[action-conditioned:done] run=${RUN_ROOT}"
