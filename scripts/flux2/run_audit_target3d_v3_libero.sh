#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
FLUX2_SRC="${FLUX2_SRC:-/data/user/gae_wam/ImageWAM/third_party/flux2}"
export PYTHONPATH="${REPO_ROOT}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
RUN_DIR="${RUN_DIR:-/data/user/gae_wam/ImageWAM/runs/target3d/libero/target3d-v3-adapt-libero-seed42-r1}"
CKPT_PATH="${CKPT_PATH:-${RUN_DIR}/checkpoints/weights/step_002000.pt}"
CONFIG_PATH="${CONFIG_PATH:-${RUN_DIR}/config.yaml}"
LOG_PATH="${LOG_PATH:-${RUN_DIR}/launcher.log}"
AUDIT_DIR="${AUDIT_DIR:-${RUN_DIR}/audits}"
AUDIT_ACTION="${AUDIT_ACTION:-all}"

LOG_REPORT="${LOG_REPORT:-${AUDIT_DIR}/v3_training_log_audit.json}"
OPENLOOP_REPORT="${OPENLOOP_REPORT:-${AUDIT_DIR}/v3_openloop_reliability_audit.json}"

run_log_audit() {
  test -f "${LOG_PATH}" || { echo "Missing training log: ${LOG_PATH}" >&2; return 2; }
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/audit_target3d_v3_run.py" \
    "${LOG_PATH}" \
    --expected-steps 2000 \
    --output "${LOG_REPORT}"
}

require_log_gate() {
  "${PYTHON_BIN}" - "${LOG_REPORT}" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
report = json.loads(path.read_text(encoding="utf-8"))
decision = report.get("decision")
print(f"[target3d-v3-audit] training decision={decision}")
if decision in {"NO_GO", "WAIT_FOR_TRAINING"}:
    raise SystemExit(3)
PY
}

run_openloop_audit() {
  test -f "${CONFIG_PATH}" || { echo "Missing saved config: ${CONFIG_PATH}" >&2; return 2; }
  test -f "${CKPT_PATH}" || { echo "Missing checkpoint: ${CKPT_PATH}" >&2; return 2; }
  "${PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/audit_target3d_v2_reliability.py" \
    --config "${CONFIG_PATH}" \
    --checkpoint "${CKPT_PATH}" \
    --output "${OPENLOOP_REPORT}" \
    --reliability-low 0.10 \
    --reliability-high 0.50 \
    --reliability-floor 0.0 \
    "$@"
}

mkdir -p "${AUDIT_DIR}"
case "${AUDIT_ACTION}" in
  log)
    run_log_audit
    ;;
  openloop)
    run_openloop_audit "$@"
    ;;
  all)
    run_log_audit
    require_log_gate
    run_openloop_audit "$@"
    ;;
  *)
    echo "AUDIT_ACTION must be log, openloop, or all; got ${AUDIT_ACTION}" >&2
    exit 2
    ;;
esac

echo "[target3d-v3-audit] log_report=${LOG_REPORT}"
if [ "${AUDIT_ACTION}" != "log" ]; then
  echo "[target3d-v3-audit] openloop_report=${OPENLOOP_REPORT}"
fi
