#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
STEP_TAG="step_005000"
EPISODES=100
SEED=42

RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_primary_from_init_scaleup15_15k"
IMAGE_RUN="${RUNS_ROOT}/robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r1/imagewam"
GEOEFFECT_RUN="${RUNS_ROOT}/robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r2-localstage/geoeffect_imagewam"
IMAGE_CKPT="${IMAGE_RUN}/checkpoints/weights/${STEP_TAG}.pt"
GEOEFFECT_CKPT="${GEOEFFECT_RUN}/checkpoints/weights/${STEP_TAG}.pt"
DATASET_STATS="${IMAGE_RUN}/dataset_stats.json"

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
MODEL_ROOT="/data/user/gae_wam/ImageWAM/checkpoints"
QWEN_MODEL="${MODEL_ROOT}/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/frozen_seed_manifests_100ep_v1/clean/robotwin_expert_eval_seeds_v1.json"
EVAL_ID="robotwin-from-init-scaleup15-step5000-dual-clean-100ep-v1"
EVAL_ROOT="${RUNS_ROOT}/evaluation/${EVAL_ID}"
IMAGE_OUTPUT_NAME="closed_loop_imagewam_from_init_step5000_scaleup15_clean_100ep_v1"
GEOEFFECT_OUTPUT_NAME="closed_loop_geoeffect_from_init_step5000_scaleup15_clean_100ep_v1"


IMAGE_CKPT_TAG="robotwin_geoeffect_primary_from_init_scaleup15_15k_robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r1"
GEOEFFECT_CKPT_TAG="robotwin_geoeffect_primary_from_init_scaleup15_15k_robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r2-localstage"
IMAGE_RESULT="${REPO_ROOT}/evaluate_results/robotwin/${IMAGE_CKPT_TAG}/${IMAGE_OUTPUT_NAME}"
GEOEFFECT_RESULT="${REPO_ROOT}/evaluate_results/robotwin/${GEOEFFECT_CKPT_TAG}/${GEOEFFECT_OUTPUT_NAME}"
REPORT_JSON="${EVAL_ROOT}/imagewam_vs_geoeffect_step5000_clean_100ep.json"
REPORT_MD="${EVAL_ROOT}/imagewam_vs_geoeffect_step5000_clean_100ep.md"

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"

fail() {
  echo "[from-init-step5000-eval:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this paired evaluation requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${IMAGE_CKPT}" "${GEOEFFECT_CKPT}" \
  "${IMAGE_RUN}/config.yaml" "${GEOEFFECT_RUN}/config.yaml" \
  "${IMAGE_RUN}/dataset_stats.json" "${GEOEFFECT_RUN}/dataset_stats.json" \
  "${SEED_MANIFEST}" "${QWEN_MODEL}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

mkdir -p "${EVAL_ROOT}/logs"

"${PYTHON_BIN}" - \
  "${IMAGE_CKPT}" "${GEOEFFECT_CKPT}" \
  "${IMAGE_RUN}" "${GEOEFFECT_RUN}" "${SEED_MANIFEST}" \
  "${EVAL_ROOT}/preflight.json" <<'PY'
import json
import sys
from pathlib import Path

import yaml

image_ckpt, geo_ckpt, image_run, geo_run, manifest_path, output_path = map(
    lambda raw: Path(raw).resolve(), sys.argv[1:]
)


assert image_ckpt.name == geo_ckpt.name == "step_005000.pt"
assert image_ckpt.stat().st_size >= 8 * 1024**3
assert geo_ckpt.stat().st_size >= 8 * 1024**3

image_cfg = yaml.safe_load((image_run / "config.yaml").read_text())
geo_cfg = yaml.safe_load((geo_run / "config.yaml").read_text())
for cfg in (image_cfg, geo_cfg):
    assert cfg["seed"] == 42
    assert cfg["batch_size"] == 8
    assert cfg["gradient_accumulation_steps"] == 6
    assert cfg["max_steps"] == 15000
for key in (
    "batch_size", "gradient_accumulation_steps", "learning_rate",
    "lr_scheduler_type", "warmup_steps", "weight_decay", "max_grad_norm",
    "mixed_precision", "seed", "max_steps",
):
    assert image_cfg[key] == geo_cfg[key], key
for key in (
    "flux2_model_path", "ae_model_path", "qwen3_model_spec",
    "action_dit_pretrained_path", "variant", "proprio_dim",
):
    assert image_cfg["model"][key] == geo_cfg["model"][key], key
assert image_cfg["data"]["train"]["episode_index_filter"] == geo_cfg["data"]["train"]["episode_index_filter"]
assert image_cfg.get("model", {}).get("geometric_effect") is None
assert geo_cfg["model"]["geometric_effect"]["enabled"] is True

image_stats = json.loads((image_run / "dataset_stats.json").read_text())
geo_stats = json.loads((geo_run / "dataset_stats.json").read_text())
assert image_stats == geo_stats

manifest = json.loads(manifest_path.read_text())
expected_tasks = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_size",
    "dump_bin_bigbin", "handover_block", "open_microwave",
    "pick_dual_bottles", "place_can_basket", "place_cans_plasticbox",
    "place_dual_shoes", "place_phone_stand", "press_stapler",
    "scan_object", "stack_blocks_three", "stack_bowls_three",
]
assert manifest["format"] == "robotwin_expert_eval_seed_manifest_v1"
assert manifest["status"] == "frozen"
assert manifest["task_config"] == "demo_clean"
assert manifest["selection_reads_policy_outputs"] is False
assert manifest["episodes_per_task"] == 100
assert manifest["task_order"] == expected_tasks
for task in expected_tasks:
    rows = manifest["tasks"][task]["accepted"]
    assert len(rows) == 100
    assert len({int(row["seed"]) for row in rows}) == 100

receipt = {
    "status": "PASS",
    "comparison": "from-init ImageWAM vs from-init mask-free GeoEffect",
    "optimizer_step": 5000,
    "tasks": len(expected_tasks),
    "episodes_per_task_per_arm": 100,
    "episodes_per_arm": 1500,
    "imagewam_checkpoint": str(image_ckpt),
    "geoeffect_checkpoint": str(geo_ckpt),
    "dataset_stats": str((image_run / "dataset_stats.json").resolve()),
    "frozen_seed_manifest": str(manifest_path),
    "same_training_exposure": True,
    "same_policy_inference_graph": True,
    "mask_or_geometry_used_at_inference": False,
    "checkpoint_step_binding": "explicit step_005000 weight exports",
    "optimizer_state_required_for_evaluation": False,
}
output_path.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY

echo "[from-init-step5000-eval:preflight] PASS"
echo "[from-init-step5000-eval:preflight] imagewam=${IMAGE_CKPT}"
echo "[from-init-step5000-eval:preflight] geoeffect=${GEOEFFECT_CKPT}"
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  exit 0
fi

exec {LOCK_FD}>"${EVAL_ROOT}/.paired-eval.lock"
flock -n "${LOCK_FD}" || fail "another step-5000 paired evaluation is active"

AVAILABLE_KIB="$(df -Pk "${EVAL_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 50 * 1024 * 1024 )) \
  || fail "evaluation requires at least 50 GiB free"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false


unset LOCAL_CKPT_ROOT

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  GPU_IDS=(0 1 2 3 4 5 6 7)
fi
(( ${#GPU_IDS[@]} >= 8 )) || fail "eight visible GPUs are required"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi is unavailable"
DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
[[ "${DRIVER_VERSION}" != *$'\n'* ]] || fail "multiple NVIDIA driver versions are visible"
VULKAN_RUNTIME_DIR="${VULKAN_RUNTIME_ROOT}/${DRIVER_VERSION}"
if [[ -f "${VULKAN_RUNTIME_DIR}/manifest.json" ]]; then
  env -u PYTHONPATH -u PYTHONHOME PYTHONNOUSERSITE=1 \
    "${PYTHON_BIN}" scripts/setup/prepare_nvidia_vulkan_runtime.py \
      --output-root "${VULKAN_RUNTIME_ROOT}" --verify-only \
      >"${EVAL_ROOT}/logs/vulkan_runtime.json"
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
  FFMPEG_SHIM_DIR="${EVAL_ROOT}/runtime/bin"
  mkdir -p "${FFMPEG_SHIM_DIR}"
  ln -sfn "$(readlink -f "${FFMPEG_BIN}")" "${FFMPEG_SHIM_DIR}/ffmpeg"
  FFMPEG_BIN="${FFMPEG_SHIM_DIR}/ffmpeg"
fi
export PATH="$(dirname "${FFMPEG_BIN}"):${PATH}"
export IMAGEIO_FFMPEG_EXE="$(readlink -f "${FFMPEG_BIN}")"

eval_complete() {
  local output_dir="$1"
  local checkpoint="$2"
  [[ -s "${output_dir}/summary.json" && ! -s "${output_dir}/failed_tasks.txt" ]] || return 1
  "${PYTHON_BIN}" - "${output_dir}" "${checkpoint}" "${SEED_MANIFEST}" <<'PY'
import json
import sys
from pathlib import Path

root, checkpoint, manifest_path = map(lambda raw: Path(raw).resolve(), sys.argv[1:])
summary = json.loads((root / "summary.json").read_text())
manifest = json.loads(manifest_path.read_text())
assert summary["phases"] == ["clean"]
assert Path(summary["contract"]["checkpoint"]).resolve() == checkpoint
assert Path(summary["contract"]["eval_seed_manifest"]).resolve() == manifest_path
assert summary["contract"]["eval_num_episodes"] == 100
assert summary["contract"]["action_horizon"] == 16
assert summary["contract"]["replan_steps"] == 16
assert summary["contract"]["num_inference_steps"] == 10
assert [row["task_name"] for row in summary["per_task"]] == manifest["task_order"]
for task in manifest["task_order"]:
    states = root / task / "episode_end_states.jsonl"
    rows = [json.loads(line) for line in states.read_text().splitlines() if line.strip()]
    observed = [int(row["seed"]) for row in rows]
    expected = [int(row["seed"]) for row in manifest["tasks"][task]["accepted"]]
    assert len(observed) == 100
    assert observed == expected
PY
}

run_arm() {
  local label="$1"
  local task_config="$2"
  local checkpoint="$3"
  local output_name="$4"
  local result_dir="$5"
  local gpu_ids="$6"
  shift 6
  local log="${EVAL_ROOT}/logs/${output_name}.log"

  if eval_complete "${result_dir}" "${checkpoint}"; then
    echo "[from-init-step5000-eval] reuse completed arm=${label} result=${result_dir}"
    return 0
  fi
  if [[ -d "${result_dir}" ]] && find "${result_dir}" -mindepth 1 -print -quit | grep -q .; then
    fail "partial result exists for ${label}; inspect before retry: ${result_dir}"
  fi

  env \
    TASK="${task_config}" USE_CLEAN_ROBOTWIN=false \
    CKPT_PATH="${checkpoint}" DATASET_STATS_PATH="${DATASET_STATS}" \
    QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${QWEN_MODEL}" \
    NUM_GPUS=4 MAX_TASKS_PER_GPU=1 PHASES='[clean]' \
    EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
    bash scripts/flux2/run_eval_flux2_robotwin.sh \
      "MULTIRUN.gpu_ids=${gpu_ids}" \
      "EVALUATION.task_name='${TASK_CSV}'" \
      "EVALUATION.output_dir=${EVAL_ROOT}/${output_name}" \
      "EVALUATION.num_inference_steps=10" \
      "EVALUATION.eval_seed_manifest=${SEED_MANIFEST}" \
      "EVALUATION.target3d_runtime.log_diagnostics=false" \
      "seed=${SEED}" "$@" \
      "++data.train.processor.mask_sidecar_dir=null" \
      "++data.train.processor.mask_required=false" \
      "++data.train.processor.geometry_sidecar_dir=null" \
      "++data.train.processor.geometry_required=false" \
      >"${log}" 2>&1

  eval_complete "${result_dir}" "${checkpoint}" \
    || fail "incomplete arm=${label}; inspect ${log}"
}

echo "[from-init-step5000-eval] launching 1500 exact clean episodes per arm"
run_arm imagewam \
  robotwin_flux2_klein_4b_matched_clean_imagewam \
  "${IMAGE_CKPT}" "${IMAGE_OUTPUT_NAME}" "${IMAGE_RESULT}" \
  "[${GPU_IDS[0]},${GPU_IDS[1]},${GPU_IDS[2]},${GPU_IDS[3]}]" &
IMAGE_PID=$!
run_arm geoeffect \
  robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
  "${GEOEFFECT_CKPT}" "${GEOEFFECT_OUTPUT_NAME}" "${GEOEFFECT_RESULT}" \
  "[${GPU_IDS[4]},${GPU_IDS[5]},${GPU_IDS[6]},${GPU_IDS[7]}]" \
  "model.geometric_effect.enabled=false" &
GEOEFFECT_PID=$!

FAILED=0
wait "${IMAGE_PID}" || FAILED=1
wait "${GEOEFFECT_PID}" || FAILED=1
(( FAILED == 0 )) || fail "one or more paired evaluation arms failed"

"${PYTHON_BIN}" scripts/analysis/summarize_robotwin_dual_eval_detailed.py \
  --image-clean "${IMAGE_RESULT}/summary.json" \
  --geoeffect-clean "${GEOEFFECT_RESULT}/summary.json" \
  --output-json "${REPORT_JSON}" --output-md "${REPORT_MD}" \
  >"${EVAL_ROOT}/logs/comparison.log" 2>&1

echo "[from-init-step5000-eval:done] imagewam=${IMAGE_RESULT}/summary.json"
echo "[from-init-step5000-eval:done] geoeffect=${GEOEFFECT_RESULT}/summary.json"
echo "[from-init-step5000-eval:done] report=${REPORT_MD}"
