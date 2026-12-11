#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
export NUM_GPUS="${NUM_GPUS:-8}"
export TARGET3D_EXECUTE="${TARGET3D_EXECUTE:-true}"
export PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
export SWEEP_ID="${SWEEP_ID:-target3d-v5-threshold-sweep-trials13-17-20260806_053736}"
export SWEEP_ROOT="${SWEEP_ROOT:-${REPO_ROOT}/evaluate_results/target3d_v5_joint_reliability/target3d_libero_target3d-v5-joint-libero-formal-s42-r1}"

candidate_complete() {
  local label="$1"
  local result_dir="${SWEEP_ROOT}/${SWEEP_ID}-${label}"
  "${PYTHON_BIN}" - "${result_dir}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary_path = root / "summary.json"
model_path = root / "model_overrides.yaml"
if not summary_path.is_file() or not model_path.is_file():
    raise SystemExit(1)
summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary.get("failed_tasks"):
    raise SystemExit(1)
results = sorted(root.glob("*/*_results.json"))
if len(results) != 8:
    raise SystemExit(1)
for path in results:
    value = json.loads(path.read_text(encoding="utf-8"))
    if int(value.get("total_episodes", -1)) != 5:
        raise SystemExit(1)
    if [int(item) for item in value.get("trial_ids", [])] != [13, 14, 15, 16, 17]:
        raise SystemExit(1)
print(f"[submit:sweep] complete -> {root}")
PY
}

cd "${REPO_ROOT}"

for label in aggressive conservative; do
  if candidate_complete "${label}"; then
    continue
  fi
  echo "[submit:sweep] ${label} is incomplete; evaluating only this arm."
  SWEEP_ACTION="${label}" \
    bash "${SCRIPT_DIR}/run_eval_target3d_v5_reliability_sweep_libero.sh"
done

echo "[submit:sweep] both candidate arms are complete; generating strict comparison."
SWEEP_ACTION=compare \
  exec bash "${SCRIPT_DIR}/run_eval_target3d_v5_reliability_sweep_libero.sh"
