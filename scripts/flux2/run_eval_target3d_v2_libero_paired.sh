#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export REPO_ROOT
export DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/data/user/gae_wam/ImageWAM/runs}"
export MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

export FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_libero_init.pt}"

export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
export MASK_SIDECAR_DIR="${MASK_SIDECAR_DIR:-${DATA_ROOT}/libero_sam3_masks_v2_3_final/merged}"
export GEOMETRY_SIDECAR_DIR="${GEOMETRY_SIDECAR_DIR:-${DATA_ROOT}/libero_target_geometry_v1_pseudo}"
export CKPT_PATH="${CKPT_PATH:-${OUTPUT_ROOT}/target3d/libero/target3d-v2-libero-seed42/checkpoints/weights/step_008000.pt}"
export DATASET_STATS_PATH="${DATASET_STATS_PATH:-${OUTPUT_ROOT}/target3d/libero/target3d-v2-libero-seed42/dataset_stats.json}"

export TASK="${TASK:-libero_flux2_klein_4b_target3d_v2_imagewam}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export NUM_GPUS="${NUM_GPUS:-8}"
export NUM_TRIALS="${NUM_TRIALS:-3}"
export TRIAL_START="${TRIAL_START:-0}"
export MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"


export CHUNK_SIZE="${CHUNK_SIZE:-5}"
export TASK_SUITE_NAMES="${TASK_SUITE_NAMES:-[libero_10,libero_goal,libero_spatial,libero_object]}"
export ACTION_HORIZON="${ACTION_HORIZON:-16}"
export REPLAN_STEPS="${REPLAN_STEPS:-12}"
export EVAL_SEED="${EVAL_SEED:-42}"
export LATENCY_WARMUP_REPLANS="${LATENCY_WARMUP_REPLANS:-5}"
export LATENCY_MEASURE_REPLANS="${LATENCY_MEASURE_REPLANS:-100}"


export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-/data/user/mask3dimagewam/.libero_target3d}"
export LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
export WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

PAIR_ACTION="${PAIR_ACTION:-both}"
PAIR_ID="${PAIR_ID:-target3d-v2-step8k-$(date -u +%Y%m%d_%H%M%S)}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_all_40_tasks.list}"
SAVE_ROLLOUT_VIDEO="${SAVE_ROLLOUT_VIDEO:-false}"
METHOD_DISPLAY_LABEL="${METHOD_DISPLAY_LABEL:-Target3D-v2}"
REPORT_TITLE="${REPORT_TITLE:-${METHOD_DISPLAY_LABEL} paired LIBERO evaluation}"

if [ ! -f "${TASK_FILE}" ]; then
  echo "[target3d-pair:error] TASK_FILE is not a file: ${TASK_FILE}" >&2
  exit 2
fi

CKPT_TAG="$("${PYTHON_BIN}" - "${CKPT_PATH}" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
parts = path.parts
if "runs" in parts:
    runs_index = len(parts) - 1 - tuple(reversed(parts)).index("runs")
    try:
        checkpoints_index = parts.index("checkpoints", runs_index + 1)
    except ValueError:
        checkpoints_index = min(runs_index + 3, len(parts))
    run_parts = parts[runs_index + 1 : checkpoints_index]
    if len(run_parts) < 2:
        raise SystemExit(f"Cannot derive checkpoint tag from {path}")
    print("_".join(run_parts))
else:
    print(path.stem)
PY
)"

PAIR_ROOT="${PAIR_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v2_paired/${CKPT_TAG}}"
ON_OUTPUT_DIR="${ON_OUTPUT_DIR:-${PAIR_ROOT}/${PAIR_ID}-on}"
OFF_OUTPUT_DIR="${OFF_OUTPUT_DIR:-${PAIR_ROOT}/${PAIR_ID}-off}"
COMPARISON_JSON="${COMPARISON_JSON:-${PAIR_ROOT}/${PAIR_ID}-comparison.json}"
COMPARISON_MD="${COMPARISON_MD:-${PAIR_ROOT}/${PAIR_ID}-comparison.md}"

is_true() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

check_osmesa() {
  if [[ "${MUJOCO_GL}" != "osmesa" && "${PYOPENGL_PLATFORM}" != "osmesa" ]]; then
    return
  fi
  "${PYTHON_BIN}" - <<'PY'
import ctypes.util

library = ctypes.util.find_library("OSMesa")
if library is None:
    raise SystemExit("OSMesa is not discoverable; install Ubuntu package libosmesa6.")
print(f"[target3d-pair] OSMesa={library}")
PY
}

run_mode() {
  local mode="$1"
  local output_dir="$2"
  shift 2
  local enabled
  case "${mode}" in
    on) enabled=true ;;
    off) enabled=false ;;
    *) echo "[target3d-pair:error] invalid mode: ${mode}" >&2; return 2 ;;
  esac

  echo "[target3d-pair] mode=${mode} target3d_enabled=${enabled}"
  echo "[target3d-pair] checkpoint=${CKPT_PATH} tasks=${TASK_FILE} trials=${NUM_TRIALS} seed=${EVAL_SEED}"
  echo "[target3d-pair] output=${output_dir}"
  NUM_GPUS="${NUM_GPUS}" J4_ACTION=eval bash "${SCRIPT_DIR}/run_target3d_j4_retry_eval.sh" \
    EVALUATION.output_dir="${output_dir}" \
    EVALUATION.mask_provider=none \
    EVALUATION.visualize_future_video=false \
    EVALUATION.save_rollout_video="${SAVE_ROLLOUT_VIDEO}" \
    EVALUATION.trial_start="${TRIAL_START}" \
    EVALUATION.target3d_runtime.latency_warmup_replans="${LATENCY_WARMUP_REPLANS}" \
    EVALUATION.target3d_runtime.latency_measure_replans="${LATENCY_MEASURE_REPLANS}" \
    MULTIRUN.task_file="${TASK_FILE}" \
    model.target_module.enabled="${enabled}" \
    seed="${EVAL_SEED}" \
    "$@"
}

compare_pair() {
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_target3d_paired_eval.py" \
    --on-dir "${ON_OUTPUT_DIR}" \
    --off-dir "${OFF_OUTPUT_DIR}" \
    --output-json "${COMPARISON_JSON}" \
    --output-md "${COMPARISON_MD}" \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials "${NUM_TRIALS}" \
    --expected-trial-start "${TRIAL_START}" \
    --method-label "${METHOD_DISPLAY_LABEL}" \
    --report-title "${REPORT_TITLE}"
}

echo "[target3d-pair] action=${PAIR_ACTION} id=${PAIR_ID} gpus=${NUM_GPUS}"
check_osmesa

case "${PAIR_ACTION}" in
  on)
    run_mode on "${ON_OUTPUT_DIR}" "$@"
    ;;
  off)
    run_mode off "${OFF_OUTPUT_DIR}" "$@"
    ;;
  both)
    run_mode on "${ON_OUTPUT_DIR}" "$@"
    run_mode off "${OFF_OUTPUT_DIR}" "$@"
    if is_true "${TARGET3D_EXECUTE}" && ! is_true "${PREFLIGHT_ONLY:-false}"; then
      compare_pair
    fi
    ;;
  compare)
    compare_pair
    ;;
  *)
    echo "[target3d-pair:error] PAIR_ACTION must be on, off, both, or compare; got ${PAIR_ACTION}" >&2
    exit 2
    ;;
esac

echo "[target3d-pair] on=${ON_OUTPUT_DIR}"
echo "[target3d-pair] off=${OFF_OUTPUT_DIR}"
if [ "${PAIR_ACTION}" = "both" ] || [ "${PAIR_ACTION}" = "compare" ]; then
  echo "[target3d-pair] comparison=${COMPARISON_MD}"
fi
