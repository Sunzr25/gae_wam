#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

BASE_RUN_DIR="${BASE_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-matched-base-libero-formal-s42-r1}"
V5_RUN_DIR="${V5_RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v5-joint-libero-formal-s42-r1}"
BASE_CKPT="${BASE_CKPT:-${BASE_RUN_DIR}/checkpoints/weights/step_030000.pt}"
BASE_STATS="${BASE_STATS:-${BASE_RUN_DIR}/dataset_stats.json}"
V5_CKPT="${V5_CKPT:-${V5_RUN_DIR}/checkpoints/weights/step_030000.pt}"
V5_STATS="${V5_STATS:-${V5_RUN_DIR}/dataset_stats.json}"

DIAG_ID="${DIAG_ID:-target3d-v5-discordant-$(date -u +%Y%m%d_%H%M%S)}"
DIAG_ROOT="${DIAG_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v5_discordant_diagnostics}"
DIAG_ACTION="${DIAG_ACTION:-all}"
NUM_GPUS="${NUM_GPUS:-1}"
MANIFEST="${MANIFEST:-${REPO_ROOT}/configs/eval/libero_target3d_v5_discordant_episodes.json}"

checkpoint_tag() {
  "${PYTHON_BIN}" - "$1" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1]).resolve()
parts = path.parts
if "runs" not in parts:
    print(path.stem)
    raise SystemExit(0)
runs_index = len(parts) - 1 - tuple(reversed(parts)).index("runs")
try:
    checkpoints_index = parts.index("checkpoints", runs_index + 1)
except ValueError:
    checkpoints_index = min(runs_index + 3, len(parts))
print("_".join(parts[runs_index + 1 : checkpoints_index]))
PY
}

BASE_TAG="$(checkpoint_tag "${BASE_CKPT}")"
V5_TAG="$(checkpoint_tag "${V5_CKPT}")"
BASE_RESULT_ROOT="${DIAG_ROOT}/${BASE_TAG}"
V5_RESULT_ROOT="${DIAG_ROOT}/${V5_TAG}"
LAUNCH_DIR="${DIAG_ROOT}/_launch/${DIAG_ID}"
REPORT_DIR="${DIAG_ROOT}/reports/${DIAG_ID}"
mkdir -p "${LAUNCH_DIR}"
exec > >(tee -a "${LAUNCH_DIR}/launcher.log") 2>&1

write_status() {
  local rc=$?
  trap - EXIT
  {
    echo "exit_code=${rc}"
    echo "finished_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "diag_id=${DIAG_ID}"
    echo "diag_root=${DIAG_ROOT}"
  } > "${LAUNCH_DIR}/run_status.txt"
  exit "${rc}"
}
trap write_status EXIT

for required in "${BASE_CKPT}" "${BASE_STATS}" "${V5_CKPT}" "${V5_STATS}" "${MANIFEST}"; do
  if [[ ! -f "${required}" ]]; then
    echo "[discordant:error] missing file: ${required}" >&2
    exit 2
  fi
done

is_execute() {
  [[ "${TARGET3D_EXECUTE:-true}" == "true" && "${PREFLIGHT_ONLY:-false}" != "true" ]]
}

TRIALS=(14 15 16 17)
TASK_FILES=(
  "${REPO_ROOT}/configs/eval/libero_target3d_v5_diagnostic_trial14.list"
  "${REPO_ROOT}/configs/eval/libero_target3d_v5_diagnostic_trial15.list"
  "${REPO_ROOT}/configs/eval/libero_target3d_v5_diagnostic_trial16.list"
  "${REPO_ROOT}/configs/eval/libero_target3d_v5_diagnostic_trial17.list"
)
TASK_COUNTS=(1 1 3 1)

result_complete() {
  local mode="$1"
  local result_dir="$2"
  local task_file="$3"
  local trial="$4"
  "${PYTHON_BIN}" - "${mode}" "${result_dir}" "${task_file}" "${trial}" <<'PY'
import json
import sys
from pathlib import Path

mode, root, task_file, trial = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
expected_trials = list(range(13, trial + 1))
if not (root / "summary.json").is_file():
    raise SystemExit(1)
tasks = []
for raw in task_file.read_text(encoding="utf-8").splitlines():
    line = raw.strip()
    if line and not line.startswith("#"):
        suite, task_id = [value.strip() for value in line.split(",")]
        tasks.append((suite, int(task_id)))
results = {}
for path in root.glob("*/*_results.json"):
    value = json.loads(path.read_text(encoding="utf-8"))
    results[(str(value["task_suite"]), int(value["task_id"]))] = (path, value)
if set(results) != set(tasks):
    raise SystemExit(1)
for task in tasks:
    path, value = results[task]
    if value.get("trial_ids") != expected_trials or int(value.get("total_episodes", -1)) != len(expected_trials):
        raise SystemExit(1)
    traces = value.get("episode_action_traces")
    if (
        not isinstance(traces, list)
        or [int(item.get("trial", -1)) for item in traces] != expected_trials
        or any(not item.get("records") for item in traces)
    ):
        raise SystemExit(1)
    videos = {
        current: list((path.parent / "videos").glob(f"*trial{current}*.mp4"))
        for current in expected_trials
    }
    if any(not current_videos for current_videos in videos.values()):
        raise SystemExit(1)
    if mode == "routed":
        target = value.get("episode_target3d_traces")
        if (
            not isinstance(target, list)
            or [int(item.get("trial", -1)) for item in target] != expected_trials
            or any(not item.get("records") for item in target)
        ):
            raise SystemExit(1)
        target_entry = next(item for item in target if int(item["trial"]) == trial)
        frame_paths = [
            Path(record["projection_frame"])
            for record in target_entry["records"]
            if record.get("projection_frame")
        ]
        if not frame_paths or any(not frame.is_file() for frame in frame_paths):
            raise SystemExit(1)
print(
    f"[discordant] complete mode={mode} trials=13..{trial} "
    f"target_trial={trial} dir={root}"
)
PY
}

run_baseline_group() {
  local trial="$1" task_file="$2" count="$3"
  local run_id="${DIAG_ID}-baseline-trial${trial}"
  local result_dir="${BASE_RESULT_ROOT}/${run_id}"
  if result_complete baseline "${result_dir}" "${task_file}" "${trial}"; then
    return
  fi
  local num_trials=$((trial - 12))
  echo "[discordant] run baseline trials=13..${trial} target_trial=${trial} tasks=${count}"
  EVAL_ID="${run_id}" EVAL_ROOT="${DIAG_ROOT}" \
  RUN_DIR="${BASE_RUN_DIR}" CKPT_PATH="${BASE_CKPT}" DATASET_STATS_PATH="${BASE_STATS}" \
  TASK_FILE="${task_file}" EXPECTED_TASK_COUNT="${count}" \
  NUM_GPUS="${NUM_GPUS}" NUM_TRIALS="${num_trials}" TRIAL_START=13 \
  CHUNK_SIZE=1 MAX_TASKS_PER_GPU=1 SAVE_ROLLOUT_VIDEO=true \
  bash "${SCRIPT_DIR}/run_eval_target3d_v5_matched_base_libero_hard.sh" \
    EVALUATION.target3d_runtime.save_action_trace=true \
    EVALUATION.target3d_runtime.log_diagnostics=false
  if is_execute; then
    result_complete baseline "${result_dir}" "${task_file}" "${trial}"
  fi
}

run_v5_group() {
  local mode="$1" trial="$2" task_file="$3" count="$4"
  local result_dir="${V5_RESULT_ROOT}/${DIAG_ID}-${mode}-trial${trial}"
  if result_complete "${mode}" "${result_dir}" "${task_file}" "${trial}"; then
    return
  fi
  local num_trials=$((trial - 12))
  echo "[discordant] run ${mode} trials=13..${trial} target_trial=${trial} tasks=${count}"
  local action="${mode}"
  [[ "${mode}" == "routed" ]] && action="routed"
  TRIPLET_ACTION="${action}" TRIPLET_ID="${DIAG_ID}-trial${trial}" \
  TRIPLET_ROOT="${V5_RESULT_ROOT}" \
  OFF_OUTPUT_DIR="${V5_RESULT_ROOT}/${DIAG_ID}-off-trial${trial}" \
  RG_OUTPUT_DIR="${V5_RESULT_ROOT}/${DIAG_ID}-routed-trial${trial}" \
  RUN_DIR="${V5_RUN_DIR}" CKPT_PATH="${V5_CKPT}" DATASET_STATS_PATH="${V5_STATS}" \
  TASK_FILE="${task_file}" EXPECTED_TASK_COUNT="${count}" \
  NUM_GPUS="${NUM_GPUS}" NUM_TRIALS="${num_trials}" TRIAL_START=13 \
  CHUNK_SIZE=1 MAX_TASKS_PER_GPU=1 SAVE_ROLLOUT_VIDEO=true \
  bash "${SCRIPT_DIR}/run_eval_target3d_v5_joint_libero_hard.sh" \
    EVALUATION.target3d_runtime.save_action_trace=true \
    EVALUATION.target3d_runtime.save_trace="$([[ "${mode}" == "routed" ]] && echo true || echo false)" \
    EVALUATION.target3d_runtime.save_projection_frames="$([[ "${mode}" == "routed" ]] && echo true || echo false)" \
    EVALUATION.target3d_runtime.log_diagnostics=false
  if is_execute; then
    result_complete "${mode}" "${result_dir}" "${task_file}" "${trial}"
  fi
}

run_mode() {
  local mode="$1"
  for index in "${!TRIALS[@]}"; do
    case "${mode}" in
      baseline) run_baseline_group "${TRIALS[index]}" "${TASK_FILES[index]}" "${TASK_COUNTS[index]}" ;;
      off|routed) run_v5_group "${mode}" "${TRIALS[index]}" "${TASK_FILES[index]}" "${TASK_COUNTS[index]}" ;;
      *) echo "[discordant:error] invalid mode: ${mode}" >&2; exit 2 ;;
    esac
  done
}

analyze_results() {
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/analyze_target3d_discordant_diagnostics.py" \
    --root "${DIAG_ROOT}" \
    --diag-id "${DIAG_ID}" \
    --manifest "${MANIFEST}" \
    --report-dir "${REPORT_DIR}" \
    --output-json "${REPORT_DIR}/comparison.json" \
    --output-md "${REPORT_DIR}/comparison.md"
}

echo "[discordant] id=${DIAG_ID} action=${DIAG_ACTION} gpus=${NUM_GPUS}"
case "${DIAG_ACTION}" in
  baseline|off|routed) run_mode "${DIAG_ACTION}" ;;
  analyze) analyze_results ;;
  all)
    run_mode baseline
    run_mode off
    run_mode routed
    if is_execute; then
      analyze_results
    else
      echo "[discordant:preflight] executions disabled; analysis skipped"
    fi
    ;;
  *)
    echo "[discordant:error] DIAG_ACTION must be baseline, off, routed, analyze, or all" >&2
    exit 2
    ;;
esac
echo "[discordant] report=${REPORT_DIR}/comparison.md"
