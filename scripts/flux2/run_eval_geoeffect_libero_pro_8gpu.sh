#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
DATA_ROOT="${DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2}"
MODEL_ROOT="${MODEL_ROOT:-/data/user/gae_wam/ImageWAM/checkpoints}"
BASE_RUN="${BASE_RUN:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
IMAGEWAM_CKPT="${IMAGEWAM_CKPT:-${BASE_RUN}/checkpoints/weights/step_030000.pt}"
GEOEFFECT_CKPT="${GEOEFFECT_CKPT:-}"
DATASET_STATS="${DATASET_STATS:-${BASE_RUN}/dataset_stats.json}"

LIBERO_PRO_DIR="${LIBERO_PRO_DIR:-${REPO_ROOT}/third_party/LIBERO-PRO}"
LIBERO_PRO_CONFIG_DIR="${LIBERO_PRO_CONFIG_DIR:-/data/user/mask3dimagewam/.liberopro_imagewam}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/configs/eval/libero_pro_official160_tasks.list}"
EXPECTED_TASK_COUNT="${EXPECTED_TASK_COUNT:-160}"
NUM_TRIALS="${NUM_TRIALS:-50}"
TRIAL_START="${TRIAL_START:-0}"
NUM_GPUS=8
MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-1}"
EVAL_SEED="${EVAL_SEED:-42}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"

PRO_EVAL_ID="${PRO_EVAL_ID:-libero-pro-geoeffect-v1-$(date -u +%Y%m%d_%H%M%S)}"
EVAL_ROOT="${EVAL_ROOT:-${REPO_ROOT}/evaluate_results/libero_pro}"
REPORT_DIR="${REPORT_DIR:-${REPO_ROOT}/artifacts/libero_pro/${PRO_EVAL_ID}}"
PROTOCOL_NAME="${PROTOCOL_NAME:-LIBERO-Pro four-axis: ImageWAM vs mask-free GeoEffect}"

FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_QWEN3_MODEL_SPEC="${FLUX2_QWEN3_MODEL_SPEC:-${MODEL_ROOT}/qwen/Qwen3-4B}"
QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"
LIBERO_WORKER_ENV_SOURCE="${LIBERO_WORKER_ENV_SOURCE:-/data/user/mask3dimagewam/.target3d_venv/bin/activate}"
WORKER_PYTHON_BIN="${WORKER_PYTHON_BIN:-${PYTHON_BIN}}"

fail() {
  echo "[libero-pro-geoeffect:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ -n "${GEOEFFECT_CKPT}" ]] || fail "set GEOEFFECT_CKPT to the selected mask-free GeoEffect checkpoint"
for path in \
  "${IMAGEWAM_CKPT}" "${GEOEFFECT_CKPT}" "${DATASET_STATS}" "${TASK_FILE}" \
  "${FLUX2_MODEL_PATH}" "${FLUX2_AE_MODEL_PATH}" \
  "${FLUX2_QWEN3_MODEL_SPEC}/config.json" \
  "${LIBERO_PRO_CONFIG_DIR}/config.yaml"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ -d "${LIBERO_PRO_DIR}/liberopro/liberopro" ]] \
  || fail "LIBERO-Pro is not installed; run scripts/setup/_install_libero_pro_env.sh"
[[ -d "${QWEN_CACHE_DIR}" ]] || fail "missing Qwen cache: ${QWEN_CACHE_DIR}"

task_count="$(awk '/^[[:space:]]*($|#)/ {next} {n++} END {print n+0}' "${TASK_FILE}")"
[[ "${task_count}" -eq "${EXPECTED_TASK_COUNT}" ]] \
  || fail "expected ${EXPECTED_TASK_COUNT} tasks, found ${task_count}: ${TASK_FILE}"
if [[ "${PREFLIGHT_ONLY}" != true ]]; then
  visible_gpus="$(nvidia-smi -L | wc -l)"
  [[ "${visible_gpus}" -eq 8 ]] || fail "expected eight visible GPUs, found ${visible_gpus}"
fi

mkdir -p "${REPORT_DIR}/logs" "${EVAL_ROOT}"
exec > >(tee -a "${REPORT_DIR}/launcher.log") 2>&1

export FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC
export QWEN_CACHE_DIR LIBERO_WORKER_ENV_SOURCE WORKER_PYTHON_BIN PYTHON_BIN
export LIBERO_PRO_DIR LIBERO_PRO_CONFIG_DIR
export LIBERO_BENCHMARK_PROVIDER=liberopro
export LIBERO_CONFIG_PATH="${LIBERO_PRO_CONFIG_DIR}"
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}:${LIBERO_PRO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL="${MUJOCO_GL:-osmesa}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-osmesa}"

echo "[libero-pro-geoeffect] id=${PRO_EVAL_ID}"
echo "[libero-pro-geoeffect] protocol=${EXPECTED_TASK_COUNT} tasks x ${NUM_TRIALS} trials, paired checkpoints"
echo "[libero-pro-geoeffect] task_file=${TASK_FILE}"
echo "[libero-pro-geoeffect] inference=plain ImageWAM/no mask/no teacher"

"${PYTHON_BIN}" - "${TASK_FILE}" <<'PY'
import sys

from experiments.libero.benchmark_backend import get_benchmark_dict

benchmarks = get_benchmark_dict()
tasks_by_suite = {}
for raw in open(sys.argv[1], encoding="utf-8"):
    line = raw.strip()
    if not line or line.startswith("#"):
        continue
    suite, task_id = line.split(",")
    tasks_by_suite.setdefault(suite, []).append(int(task_id))
for suite, task_ids in tasks_by_suite.items():
    if suite not in benchmarks:
        raise RuntimeError(f"Unregistered LIBERO-Pro suite: {suite}")
    benchmark = benchmarks[suite]()
    invalid = [task_id for task_id in task_ids if task_id >= benchmark.n_tasks]
    if invalid:
        raise RuntimeError(f"Invalid task ids for {suite}: {invalid}")
print("[libero-pro-geoeffect] benchmark preflight: PASS")
PY

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-pro-geoeffect] preflight complete; rollout skipped"
  exit 0
fi

declare -A CKPTS=(
  [imagewam]="${IMAGEWAM_CKPT}"
  [geoeffect]="${GEOEFFECT_CKPT}"
)
declare -A RESULT_DIRS=()

resolve_result_dir() {
  local run_id="$1"
  local -a summaries=()
  mapfile -t summaries < <(
    find "${EVAL_ROOT}" -mindepth 2 -maxdepth 3 -type f \
      -path "*/${run_id}/summary.json" -size +0c -print
  )
  if [[ "${#summaries[@]}" -eq 1 ]]; then
    dirname "${summaries[0]}"
  fi
}

is_complete() {
  local result_dir="$1"
  [[ -n "${result_dir}" ]] || return 1
  "${PYTHON_BIN}" scripts/analysis/target3d_eval_manifest.py inspect \
    --result-dir "${result_dir}" \
    --task-file "${TASK_FILE}" \
    --num-trials "${NUM_TRIALS}" \
    --trial-start "${TRIAL_START}" \
    --expected-task-count "${EXPECTED_TASK_COUNT}" \
    --expected-action-mode baseline >/dev/null 2>&1
}

run_arm() {
  local arm="$1"
  local checkpoint="${CKPTS[${arm}]}"
  local run_id="${PRO_EVAL_ID}-${arm}"
  local result_dir
  result_dir="$(resolve_result_dir "${run_id}")"
  if is_complete "${result_dir}"; then
    echo "[libero-pro-geoeffect] reuse arm=${arm} dir=${result_dir}"
    RESULT_DIRS["${arm}"]="${result_dir}"
    return
  fi

  echo "[libero-pro-geoeffect] arm=${arm} checkpoint=${checkpoint}"
  (
    cd "${REPO_ROOT}"
    TASK=libero_flux2_klein_4b_base_imagewam \
    CKPT_PATH="${checkpoint}" \
    DATASET_STATS_PATH="${DATASET_STATS}" \
    LIBERO_PRO_TASK_FILE="${TASK_FILE}" \
    NUM_GPUS="${NUM_GPUS}" \
    MAX_TASKS_PER_GPU="${MAX_TASKS_PER_GPU}" \
    CHUNK_SIZE="${CHUNK_SIZE}" \
    NUM_TRIALS="${NUM_TRIALS}" \
    TRIAL_START="${TRIAL_START}" \
      bash "${SCRIPT_DIR}/run_eval_flux2_libero_pro.sh" \
        EVALUATION.output_dir="${EVAL_ROOT}/${run_id}" \
        seed="${EVAL_SEED}"
  ) 2>&1 | tee "${REPORT_DIR}/logs/eval_${arm}.log"

  result_dir="$(resolve_result_dir "${run_id}")"
  is_complete "${result_dir}" \
    || fail "arm=${arm} returned without a complete result: ${result_dir:-unresolved}"
  RESULT_DIRS["${arm}"]="${result_dir}"
  printf '%s\n' "${result_dir}" > "${REPORT_DIR}/${arm}_result_dir.txt"
}

run_arm imagewam
run_arm geoeffect

"${PYTHON_BIN}" scripts/analysis/compare_libero_policy_arms.py \
  --arm "imagewam=${RESULT_DIRS[imagewam]}" \
  --arm "geoeffect=${RESULT_DIRS[geoeffect]}" \
  --expected-task-file "${TASK_FILE}" \
  --expected-trials "${NUM_TRIALS}" \
  --expected-trial-start "${TRIAL_START}" \
  --protocol-name "${PROTOCOL_NAME}" \
  --output-json "${REPORT_DIR}/comparison.json" \
  --output-md "${REPORT_DIR}/comparison.md"

cat > "${REPORT_DIR}/eval_status.txt" <<EOF
status=completed
finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
imagewam_result=${RESULT_DIRS[imagewam]}
geoeffect_result=${RESULT_DIRS[geoeffect]}
comparison=${REPORT_DIR}/comparison.json
EOF
echo "[libero-pro-geoeffect] complete report=${REPORT_DIR}/comparison.md"
