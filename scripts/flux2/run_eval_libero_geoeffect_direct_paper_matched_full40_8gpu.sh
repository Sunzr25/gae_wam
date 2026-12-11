#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"

METHOD_RUN_ID="libero-geoeffect-direct-paper-matched-e10-lw0p02-seed42-r1"
METHOD_ROOT="/data/user/gae_wam/ImageWAM/runs/${METHOD_RUN_ID}"
METHOD_CKPT="${METHOD_ROOT}/checkpoints/weights/step_034720.pt"
METHOD_STATS="${METHOD_ROOT}/dataset_stats.json"
METHOD_STATE="${METHOD_ROOT}/checkpoints/state/step_034720/trainer_state.json"
METHOD_CONFIG="${METHOD_ROOT}/config.yaml"

PAIR_ID="libero-geoeffect-direct-paper-e10-seed42-full40-t0-24-r1"
EVAL_ROOT="${REPO_ROOT}/evaluate_results/libero_geoeffect_paper_matched_full40"
REPORT_ROOT="${METHOD_ROOT}/evaluation/full40_t0_24_direct"
BASELINE_RESULT="${EVAL_ROOT}/model/libero-geoeffect-paper-e10-seed42-full40-t0-24-r2-imagewam-release"
BASE_POINTER="${EVAL_ROOT}/_launch/${PAIR_ID}-imagewam-release/resolved_result_dir.txt"
METHOD_POINTER="${EVAL_ROOT}/_launch/${PAIR_ID}-geoeffect/resolved_result_dir.txt"
V1_2D3D_RESULT="${EVAL_ROOT}/libero-geoeffect-paper-matched-e10-lw0p02-seed42-r1/libero-geoeffect-paper-e10-seed42-full40-t0-24-r2-geoeffect"
TASK_FILE="${REPO_ROOT}/configs/eval/libero_all_40_tasks.list"

fail() {
  echo "[libero-direct-paper-eval:error] $*" >&2
  exit 2
}

case "${PREFLIGHT_ONLY}" in true|false) ;; *) fail "PREFLIGHT_ONLY must be true or false" ;; esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "this full40 evaluation requires NUM_GPUS=8"
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"
for path in \
  "${METHOD_CKPT}" "${METHOD_STATS}" "${METHOD_STATE}" "${METHOD_CONFIG}" \
  "${BASELINE_RESULT}/summary.json" "${V1_2D3D_RESULT}/summary.json" \
  "${TASK_FILE}"; do
  [[ -s "${path}" ]] || fail "missing required input: ${path}"
done
[[ ! -s "${BASELINE_RESULT}/failed_tasks.txt" ]] \
  || fail "the reusable ImageWAM baseline contains failed tasks"

mkdir -p "${REPORT_ROOT}" "$(dirname "${BASE_POINTER}")"
"${PYTHON_BIN}" - \
  "${METHOD_ROOT}" "${BASELINE_RESULT}" "${REPORT_ROOT}/preflight.json" <<'PY'
import json
import sys
from pathlib import Path

import yaml

method_root, baseline_result, output = map(
    lambda raw: Path(raw).resolve(), sys.argv[1:]
)
state = json.loads(
    (method_root / "checkpoints/state/step_034720/trainer_state.json").read_text()
)
config = yaml.safe_load((method_root / "config.yaml").read_text())
baseline = json.loads((baseline_result / "summary.json").read_text())

assert state["global_step"] == 34720
assert config["seed"] == 42
assert config["num_epochs"] == 10
effect = config["model"]["geometric_effect"]
assert effect["enabled"] is True
assert effect["supervision_mode"] == "direct_alignment"
assert effect["effect_dim"] == 12
assert float(effect["loss_weight"]) == 0.02
assert float(effect["alignment"]["edit_weight"]) == 0.0
assert float(effect["alignment"]["action_weight"]) == 0.0
assert float(effect["alignment"]["agreement_weight"]) == 0.5
assert config["model"]["mask_enabled"] is False
assert len(baseline["task_results"]) == 40

receipt = {
    "status": "PASS",
    "method": "DirectAlign without teacher",
    "method_checkpoint": str(
        method_root / "checkpoints/weights/step_034720.pt"
    ),
    "optimizer_step": 34720,
    "supervision_mode": "direct_alignment",
    "loss_weight": 0.02,
    "baseline_result": str(baseline_result),
    "baseline_average_success_rate_percent": baseline["overall"][
        "average_success_rate"
    ],
    "task_count": 40,
    "trials_per_task": 25,
    "episodes_per_method_arm": 1000,
    "mask_provider_at_inference": "none",
    "inference_graph": "plain ImageWAM",
}
output.write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
PY


if [[ -s "${BASE_POINTER}" ]]; then
  [[ "$(head -n 1 "${BASE_POINTER}")" == "${BASELINE_RESULT}" ]] \
    || fail "baseline pointer already binds a different result: ${BASE_POINTER}"
else
  printf '%s\n' "${BASELINE_RESULT}" >"${BASE_POINTER}"
fi

echo "[libero-direct-paper-eval:preflight] PASS checkpoint=${METHOD_CKPT}"
echo "[libero-direct-paper-eval] reuse ImageWAM baseline=${BASELINE_RESULT}"

export NUM_GPUS PREFLIGHT_ONLY PAIR_ID EVAL_ROOT METHOD_RUN_ID METHOD_ROOT
export METHOD_CKPT METHOD_STATS REPORT_ROOT
env EVAL_ACTION=both \
  bash "${SCRIPT_DIR}/run_eval_libero_geoeffect_paper_matched_full40_8gpu.sh"

if [[ "${PREFLIGHT_ONLY}" == "true" ]]; then
  exit 0
fi
[[ -s "${METHOD_POINTER}" ]] || fail "method result pointer was not created"
METHOD_RESULT="$(head -n 1 "${METHOD_POINTER}")"
[[ -s "${METHOD_RESULT}/summary.json" ]] \
  || fail "method summary is missing: ${METHOD_RESULT}"

PYTHONPATH="${REPO_ROOT}/scripts/analysis${PYTHONPATH:+:${PYTHONPATH}}" \
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/compare_libero_policy_arms.py" \
    --arm "imagewam=${BASELINE_RESULT}" \
    --arm "geoeffect_2d3d=${V1_2D3D_RESULT}" \
    --arm "directalign=${METHOD_RESULT}" \
    --expected-task-file "${TASK_FILE}" \
    --expected-trials 25 --expected-trial-start 0 \
    --protocol-name "Paper-matched LIBERO: ImageWAM vs GeoEffect 2D+3D vs DirectAlign" \
    --output-json "${REPORT_ROOT}/threeway_comparison.json" \
    --output-md "${REPORT_ROOT}/threeway_comparison.md"

echo "[libero-direct-paper-eval:done] paired_report=${REPORT_ROOT}/comparison.md"
echo "[libero-direct-paper-eval:done] threeway_report=${REPORT_ROOT}/threeway_comparison.md"
