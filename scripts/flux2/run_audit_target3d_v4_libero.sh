#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"

RUN_DIR="${RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v4-adapt-libero-seed42}"
CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_004000.pt}"
CONFIG_PATH="${CONFIG_PATH:-${RUN_DIR}/config.yaml}"
LOG_PATH="${LOG_PATH:-${RUN_DIR}/launcher.log}"
AUDIT_DIR="${AUDIT_DIR:-${RUN_DIR}/audits}"
AUDIT_ACTION="${AUDIT_ACTION:-all}"

LOG_REPORT="${LOG_REPORT:-${AUDIT_DIR}/v4_training_log_audit.json}"
TEACHER_REPORT="${TEACHER_REPORT:-${AUDIT_DIR}/v4_teacher_prediction_audit_256.json}"
OPENLOOP_REPORT="${OPENLOOP_REPORT:-${AUDIT_DIR}/v4_openloop_reliability_audit.json}"
V4_MODEL_CONFIG="${V4_MODEL_CONFIG:-${REPO_ROOT}/configs/model/target3d_v4_reliability_imagewam_flux2_klein_4b.yaml}"

run_log_audit() {
  test -f "${LOG_PATH}" || { echo "Missing training log: ${LOG_PATH}" >&2; return 2; }
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/audit_target3d_v4_run.py" \
    "${LOG_PATH}" --expected-steps 4000 --output "${LOG_REPORT}"
}

require_log_gate() {
  "${PYTHON_BIN}" - "${LOG_REPORT}" <<'PY'
import json
import pathlib
import sys
report = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
print(f"[target3d-v4-audit] training decision={report.get('decision')}")
if report.get("status") in {"fail", "pending"}:
    raise SystemExit(3)
PY
}

run_teacher_audit() {
  test -f "${CONFIG_PATH}" || { echo "Missing saved config: ${CONFIG_PATH}" >&2; return 2; }
  test -f "${CKPT_PATH}" || { echo "Missing checkpoint: ${CKPT_PATH}" >&2; return 2; }
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/audit_target3d_v3_teacher_labels.py" \
    --base-config "${CONFIG_PATH}" \
    --v3-model-config "${V4_MODEL_CONFIG}" \
    --checkpoint "${CKPT_PATH}" \
    --output "${TEACHER_REPORT}" \
    --sample-count 256 \
    --sample-seed 20260803 \
    --sigmas-m 0.05 \
    --device cuda
}

require_teacher_gate() {
  "${PYTHON_BIN}" - "${TEACHER_REPORT}" <<'PY'
import json
import pathlib
import sys
report = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
summary = report["sigma_summaries"]["0.050000"]
prediction = summary["prediction"]
checks = {
    "valid_samples>=50": report.get("valid_samples", 0) >= 50,
    "mae<=0.25": prediction.get("mae") is not None and prediction["mae"] <= 0.25,
    "spearman>=0.35": prediction.get("spearman") is not None and prediction["spearman"] >= 0.35,
    "high_low_gap>=0.15": prediction.get("high_minus_low_score") is not None and prediction["high_minus_low_score"] >= 0.15,
    "high_auc>=0.70": prediction.get("high_quality_auc") is not None and prediction["high_quality_auc"] >= 0.70,
}
for name, passed in checks.items():
    print(f"[target3d-v4-audit] teacher {name}: {'PASS' if passed else 'FAIL'}")
if not all(checks.values()):
    raise SystemExit(4)
PY
}

run_openloop_audit() {
  test -f "${CONFIG_PATH}" || { echo "Missing saved config: ${CONFIG_PATH}" >&2; return 2; }
  test -f "${CKPT_PATH}" || { echo "Missing checkpoint: ${CKPT_PATH}" >&2; return 2; }
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/audit_target3d_v2_reliability.py" \
    --config "${CONFIG_PATH}" \
    --checkpoint "${CKPT_PATH}" \
    --output "${OPENLOOP_REPORT}" \
    --reliability-low 0.25 \
    --reliability-high 0.60 \
    --reliability-floor 0.0 \
    "$@"
}

mkdir -p "${AUDIT_DIR}"
case "${AUDIT_ACTION}" in
  log)
    run_log_audit
    ;;
  teacher)
    run_teacher_audit
    ;;
  openloop)
    run_openloop_audit "$@"
    ;;
  all)
    run_log_audit
    require_log_gate
    run_teacher_audit
    require_teacher_gate
    run_openloop_audit "$@"
    ;;
  *)
    echo "AUDIT_ACTION must be log, teacher, openloop, or all; got ${AUDIT_ACTION}" >&2
    exit 2
    ;;
esac

echo "[target3d-v4-audit] log_report=${LOG_REPORT}"
echo "[target3d-v4-audit] teacher_report=${TEACHER_REPORT}"
echo "[target3d-v4-audit] openloop_report=${OPENLOOP_REPORT}"
