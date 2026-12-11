#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
EPISODES="${EVAL_NUM_EPISODES:-100}"
SEED=42
STEP_TAG="step_015000"

RUNS_ROOT="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_primary_from_init_scaleup15_15k"
RUN_ID="robotwin-geoeffect-primary-from-init-scaleup15-s15000-seed42-r2-localstage"
GEOEFFECT_RUN="${RUNS_ROOT}/${RUN_ID}/geoeffect_imagewam"
GEOEFFECT_CKPT="${GEOEFFECT_RUN}/checkpoints/weights/${STEP_TAG}.pt"
DATASET_STATS="${GEOEFFECT_RUN}/dataset_stats.json"

ROBOTWIN_DATA_ROOT="/data/user/gae_wam/ImageWAM/data/robotwin2.0"
PREP_ROOT="${ROBOTWIN_DATA_ROOT}/imagewam_prepared"
QWEN_CACHE_DIR="${PREP_ROOT}/flux2_qwen3_cache_4b_len512_compact"
QWEN_MODEL="/data/user/gae_wam/ImageWAM/checkpoints/qwen/Qwen3-4B"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
VULKAN_RUNTIME_ROOT="${ROBOTWIN_VULKAN_RUNTIME_ROOT:-${REPO_ROOT}/artifacts/runtime/nvidia-vulkan}"

SEED_MANIFEST="/data/user/gae_wam/ImageWAM/runs/robotwin_geoeffect_scaleup15_resolved_v2/robotwin-geoeffect-scaleup15-resolved-epoch5-seed42-r1/frozen_seed_manifests_100ep_v1/clean/robotwin_expert_eval_seeds_v1.json"
EVAL_ID="robotwin-from-init-scaleup15-step15000-geoeffect-clean-${EPISODES}ep-v1"
EVAL_ROOT="${RUNS_ROOT}/evaluation/${EVAL_ID}"
OUTPUT_NAME="closed_loop_geoeffect_from_init_step15000_scaleup15_clean_${EPISODES}ep_v1"
CKPT_TAG="robotwin_geoeffect_primary_from_init_scaleup15_15k_${RUN_ID}"
RESULT_DIR="${REPO_ROOT}/evaluate_results/robotwin/${CKPT_TAG}/${OUTPUT_NAME}"

TASKS=(
  adjust_bottle beat_block_hammer blocks_ranking_size dump_bin_bigbin
  handover_block open_microwave pick_dual_bottles place_can_basket
  place_cans_plasticbox place_dual_shoes place_phone_stand press_stapler
  scan_object stack_blocks_three stack_bowls_three
)
TASK_CSV="$(IFS=,; echo "${TASKS[*]}")"

fail() {
  echo "[from-init-step15000-geoeffect-eval:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this evaluation requires NUM_GPUS=8"
[[ "${EPISODES}" -eq 100 ]] || fail "the registered comparison requires EVAL_NUM_EPISODES=100"
[[ -x "${PYTHON_BIN}" ]] || fail "Python is not executable: ${PYTHON_BIN}"
imagewam_require_env FLUX2_SRC
imagewam_require_env FLUX2_MODEL_PATH
imagewam_require_env FLUX2_AE_MODEL_PATH

for path in \
  "${GEOEFFECT_CKPT}" "${GEOEFFECT_RUN}/config.yaml" "${DATASET_STATS}" \
  "${SEED_MANIFEST}" "${QWEN_MODEL}/config.json"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"
[[ -d "${LEROBOT_SRC}/src/lerobot" ]] || fail "missing pinned LeRobot source: ${LEROBOT_SRC}"

mkdir -p "${EVAL_ROOT}/logs"

"${PYTHON_BIN}" - \
  "${GEOEFFECT_CKPT}" "${GEOEFFECT_RUN}" "${SEED_MANIFEST}" \
  "${EVAL_ROOT}/preflight.json" <<'PY'
import json
import sys
from pathlib import Path

import yaml

checkpoint, run_dir, manifest_path, output_path = map(
    lambda raw: Path(raw).resolve(), sys.argv[1:]
)
assert checkpoint.name == "step_015000.pt"
assert checkpoint.stat().st_size >= 8 * 1024**3

cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
assert cfg["seed"] == 42
assert cfg["batch_size"] == 8
assert cfg["gradient_accumulation_steps"] == 6
assert cfg["max_steps"] == 15000
assert cfg["resume"] is None
assert cfg["model"]["geometric_effect"]["enabled"] is True
assert cfg["model"]["geometric_effect"]["teacher"]["enable_3d"] is True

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
    "arm": "from-init mask-free GeoEffect",
    "optimizer_step": 15000,
    "tasks": len(expected_tasks),
    "episodes_per_task": 100,
    "episodes": 1500,
    "checkpoint": str(checkpoint),
    "dataset_stats": str((run_dir / "dataset_stats.json").resolve()),
    "frozen_seed_manifest": str(manifest_path),
    "mask_or_geometry_used_at_inference": False,
    "inference_geometric_effect_disabled": True,
}
output_path.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY

echo "[from-init-step15000-geoeffect-eval:preflight] PASS"
echo "[from-init-step15000-geoeffect-eval:preflight] checkpoint=${GEOEFFECT_CKPT}"
if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  exit 0
fi

exec {LOCK_FD}>"${EVAL_ROOT}/.eval.lock"
flock -n "${LOCK_FD}" || fail "another step-15000 evaluation is active"

AVAILABLE_KIB="$(df -Pk "${EVAL_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 25 * 1024 * 1024 )) \
  || fail "evaluation requires at least 25 GiB free"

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
GPU_LIST="[$(IFS=,; echo "${GPU_IDS[*]:0:8}")]"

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
  [[ -s "${RESULT_DIR}/summary.json" && ! -s "${RESULT_DIR}/failed_tasks.txt" ]] || return 1
  "${PYTHON_BIN}" - "${RESULT_DIR}" "${GEOEFFECT_CKPT}" "${SEED_MANIFEST}" <<'PY'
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
    rows = [
        json.loads(line)
        for line in (root / task / "episode_end_states.jsonl").read_text().splitlines()
        if line.strip()
    ]
    observed = [int(row["seed"]) for row in rows]
    expected = [int(row["seed"]) for row in manifest["tasks"][task]["accepted"]]
    assert len(observed) == 100
    assert observed == expected
PY
}

if eval_complete; then
  echo "[from-init-step15000-geoeffect-eval] reuse completed result=${RESULT_DIR}"
  exit 0
fi
if [[ -d "${RESULT_DIR}" ]] && find "${RESULT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  fail "partial result exists; inspect before retry: ${RESULT_DIR}"
fi

LOG="${EVAL_ROOT}/logs/${OUTPUT_NAME}.log"
echo "[from-init-step15000-geoeffect-eval] launching 15 tasks x 100 clean episodes on 8 GPUs"
env \
  TASK=robotwin_flux2_klein_4b_geoeffect_nomask_clean_imagewam \
  USE_CLEAN_ROBOTWIN=false \
  CKPT_PATH="${GEOEFFECT_CKPT}" DATASET_STATS_PATH="${DATASET_STATS}" \
  QWEN_CACHE_DIR="${QWEN_CACHE_DIR}" FLUX2_QWEN3_MODEL_SPEC="${QWEN_MODEL}" \
  NUM_GPUS=8 MAX_TASKS_PER_GPU=1 PHASES='[clean]' \
  EVAL_NUM_EPISODES="${EPISODES}" ACTION_HORIZON=16 REPLAN_STEPS=16 \
  bash scripts/flux2/run_eval_flux2_robotwin.sh \
    "MULTIRUN.gpu_ids=${GPU_LIST}" \
    "EVALUATION.task_name='${TASK_CSV}'" \
    "EVALUATION.output_dir=${EVAL_ROOT}/${OUTPUT_NAME}" \
    "EVALUATION.num_inference_steps=10" \
    "EVALUATION.eval_seed_manifest=${SEED_MANIFEST}" \
    "EVALUATION.target3d_runtime.log_diagnostics=false" \
    "seed=${SEED}" \
    "model.geometric_effect.enabled=false" \
    "++data.train.processor.mask_sidecar_dir=null" \
    "++data.train.processor.mask_required=false" \
    "++data.train.processor.geometry_sidecar_dir=null" \
    "++data.train.processor.geometry_required=false" \
    >"${LOG}" 2>&1

eval_complete || fail "incomplete evaluation; inspect ${LOG}"
echo "[from-init-step15000-geoeffect-eval:done] result=${RESULT_DIR}/summary.json"

