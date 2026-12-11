#!/usr/bin/env bash
set -euo pipefail


for name in \
  SMOKE_NAME \
  SMOKE_RUN_DIR \
  SMOKE_TRAIN_SCRIPT \
  SMOKE_AUDIT_SCRIPT \
  SMOKE_AUDIT_LABEL \
  SMOKE_REPORT_DIR \
  SMOKE_EXPECTED_CKPT \
  SMOKE_EXPECTED_BASE_CKPT \
  SMOKE_EXPECTED_REFERENCE_CONFIG \
  SMOKE_EXPECTED_AUDIT_METHOD \
  SMOKE_TRAINER_STATE \
  SMOKE_EXPECTED_STEPS \
  SMOKE_SCIENTIFIC_CHECKS \
  SMOKE_PYTHON_BIN; do
  if [[ -z "${!name:-}" ]]; then
    echo "[smoke-pipeline:error] required environment variable is empty: ${name}" >&2
    exit 2
  fi
done
if [[ "$#" -ne 0 ]]; then
  echo "[smoke-pipeline:error] positional arguments are not accepted." >&2
  exit 2
fi
if [[ ! "${SMOKE_AUDIT_LABEL}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
  echo "[smoke-pipeline:error] invalid SMOKE_AUDIT_LABEL=${SMOKE_AUDIT_LABEL}" >&2
  exit 2
fi
if [[ ! "${SMOKE_EXPECTED_STEPS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "[smoke-pipeline:error] SMOKE_EXPECTED_STEPS must be a positive integer." >&2
  exit 2
fi
for script in "${SMOKE_TRAIN_SCRIPT}" "${SMOKE_AUDIT_SCRIPT}"; do
  if [[ ! -f "${script}" ]]; then
    echo "[smoke-pipeline:error] missing pipeline script: ${script}" >&2
    exit 2
  fi
done
if [[ ! -x "${SMOKE_PYTHON_BIN}" ]]; then
  echo "[smoke-pipeline:error] SMOKE_PYTHON_BIN is not executable: ${SMOKE_PYTHON_BIN}" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUN_PARENT="$(dirname "${SMOKE_RUN_DIR}")"
STATUS_DIR="${RUN_PARENT}/_pipeline_status/${SMOKE_NAME}"
STATUS_FILE="${STATUS_DIR}/pipeline_status.txt"
mkdir -p "${STATUS_DIR}"

case "${PIPELINE_PLAN_ONLY:-false}" in
  true)


    STATUS_FILE="${STATUS_DIR}/pipeline_plan_status.txt"
    ;;
  false) ;;
  *)
    echo "[smoke-pipeline:error] PIPELINE_PLAN_ONLY must be true or false." >&2
    exit 2
    ;;
esac

PIPELINE_MODE="${PIPELINE_MODE:-auto}"
STRICT_NO_GO="${PIPELINE_STRICT_NO_GO:-${SMOKE_STRICT_RESULT_EXIT:-false}}"
case "${PIPELINE_MODE}" in
  auto|fresh|audit-only) ;;
  *)
    echo "[smoke-pipeline:error] PIPELINE_MODE must be auto, fresh, or audit-only." >&2
    exit 2
    ;;
esac
case "${STRICT_NO_GO}" in
  true|false) ;;
  *)
    echo "[smoke-pipeline:error] PIPELINE_STRICT_NO_GO must be true or false." >&2
    exit 2
    ;;
esac

TRAINING_STATE="not_started"
TRAINING_EXIT_CODE=""
AUDIT_STATE="not_started"
STRICT_AUDIT_RC=""
SCIENTIFIC_DECISION=""
EVAL_STATE="not_configured"
EVAL_EXIT_CODE=""
PLATFORM_EXIT_CODE=""
ATTEMPT_ID=""
CURRENT_PHASE="preflight"

write_pipeline_status() {
  local state="$1"
  local phase="$2"
  local detail="${3:-}"
  local temporary="${STATUS_FILE}.tmp.$$"
  {
    printf 'state=%s\n' "${state}"
    printf 'phase=%s\n' "${phase}"
    printf 'smoke_name=%s\n' "${SMOKE_NAME}"
    printf 'run_dir=%s\n' "${SMOKE_RUN_DIR}"
    printf 'training_state=%s\n' "${TRAINING_STATE}"
    printf 'training_exit_code=%s\n' "${TRAINING_EXIT_CODE}"
    printf 'audit_state=%s\n' "${AUDIT_STATE}"
    printf 'strict_audit_exit_code=%s\n' "${STRICT_AUDIT_RC}"
    printf 'scientific_decision=%s\n' "${SCIENTIFIC_DECISION}"
    printf 'eval_state=%s\n' "${EVAL_STATE}"
    printf 'eval_exit_code=%s\n' "${EVAL_EXIT_CODE}"
    printf 'strict_no_go_mode=%s\n' "${STRICT_NO_GO}"
    printf 'platform_exit_code=%s\n' "${PLATFORM_EXIT_CODE}"
    printf 'attempt_id=%s\n' "${ATTEMPT_ID}"
    printf 'detail=%s\n' "${detail}"
    printf 'updated_utc=%s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  } > "${temporary}"
  mv "${temporary}" "${STATUS_FILE}"
}

LOCK_DIR="${STATUS_DIR}/active.lock"
LOCK_TOKEN="$(hostname)-$$-$(date -u '+%Y%m%dT%H%M%SZ')-${RANDOM}-${RANDOM}"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  if [[ "${PIPELINE_RECOVER_STALE_LOCK:-false}" != "true" ]]; then
    echo "[smoke-pipeline:error] pipeline lock exists: ${LOCK_DIR}" >&2
    echo "[smoke-pipeline:error] inspect owner.txt; set PIPELINE_RECOVER_STALE_LOCK=true only after confirming it is stale." >&2
    exit 3
  fi
  OWNER_HOST="$(awk -F= '$1 == "host" {print $2}' "${LOCK_DIR}/owner.txt" 2>/dev/null || true)"
  OWNER_PID="$(awk -F= '$1 == "pid" {print $2}' "${LOCK_DIR}/owner.txt" 2>/dev/null || true)"
  if [[ "${OWNER_HOST}" == "$(hostname)" && "${OWNER_PID}" =~ ^[1-9][0-9]*$ ]] && kill -0 "${OWNER_PID}" 2>/dev/null; then
    echo "[smoke-pipeline:error] refusing to recover a live local owner pid=${OWNER_PID}." >&2
    exit 3
  fi
  STALE_LOCK="${LOCK_DIR}.stale.$(date -u '+%Y%m%dT%H%M%SZ').$$"
  if ! mv "${LOCK_DIR}" "${STALE_LOCK}" || ! mkdir "${LOCK_DIR}"; then
    echo "[smoke-pipeline:error] could not recover stale lock safely." >&2
    exit 3
  fi
  echo "[smoke-pipeline] archived explicitly recovered lock: ${STALE_LOCK}"
fi
printf 'token=%s\npid=%s\nhost=%s\nstarted_utc=%s\n' \
  "${LOCK_TOKEN}" "$$" "$(hostname)" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
  > "${LOCK_DIR}/owner.txt"

release_pipeline_lock() {
  local current_token=""
  if [[ -f "${LOCK_DIR}/owner.txt" ]]; then
    current_token="$(awk -F= '$1 == "token" {print $2}' "${LOCK_DIR}/owner.txt" 2>/dev/null || true)"
  fi
  if [[ "${current_token}" != "${LOCK_TOKEN}" ]]; then
    return 0
  fi
  rm -f "${LOCK_DIR}/owner.txt"
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}
handle_signal() {
  local signal_name="$1"
  local exit_code="$2"
  PLATFORM_EXIT_CODE="${exit_code}"
  if [[ "${EVAL_STATE}" == "running" ]]; then
    EVAL_STATE="interrupted"
  elif [[ "${AUDIT_STATE}" == "running" ]]; then
    AUDIT_STATE="interrupted"
  elif [[ "${TRAINING_STATE}" == "running" ]]; then
    TRAINING_STATE="interrupted"
    AUDIT_STATE="skipped_training_interrupted"
  fi
  write_pipeline_status "interrupted" "${CURRENT_PHASE}" "signal=${signal_name}"
  trap - EXIT INT TERM HUP
  release_pipeline_lock
  exit "${exit_code}"
}
trap release_pipeline_lock EXIT
trap 'handle_signal INT 130' INT
trap 'handle_signal TERM 143' TERM
trap 'handle_signal HUP 129' HUP

if [[ -n "${SMOKE_EVAL_SCRIPT:-}" ]]; then
  if [[ ! -f "${SMOKE_EVAL_SCRIPT}" ]]; then
    echo "[smoke-pipeline:error] missing evaluation script: ${SMOKE_EVAL_SCRIPT}" >&2
    exit 2
  fi
  EVAL_STATE="not_started"
fi
case "${SMOKE_EVAL_ON_NO_GO:-true}" in
  true|false) ;;
  *)
    echo "[smoke-pipeline:error] SMOKE_EVAL_ON_NO_GO must be true or false." >&2
    exit 2
    ;;
esac

write_pipeline_status "running" "preflight" "mode=${PIPELINE_MODE}"

if [[ "${PIPELINE_PLAN_ONLY:-false}" == "true" ]]; then
  CURRENT_PHASE="plan"
  set +e
  env -u BASH_ENV -u PYTHONHOME -u PYTHONPATH -u PYTHONUSERBASE \
    PYTHON_BIN="${SMOKE_PYTHON_BIN}" \
    PYTHONNOUSERSITE=1 \
    RUN_ID="${SMOKE_NAME}" \
    TARGET3D_EXECUTE=false \
    bash "${SMOKE_TRAIN_SCRIPT}"
  PLAN_RC=$?
  set -e
  PLATFORM_EXIT_CODE="${PLAN_RC}"
  if [[ "${PLAN_RC}" -eq 0 ]]; then
    TRAINING_STATE="planned"
    if [[ -n "${SMOKE_EVAL_SCRIPT:-}" ]]; then
      EVAL_STATE="planned_after_training"
    fi
    write_pipeline_status "completed" "plan" "dry-run only"
  else
    TRAINING_STATE="plan_failed"
    write_pipeline_status "failed" "plan" "plan_rc=${PLAN_RC}"
  fi
  exit "${PLAN_RC}"
fi

training_complete=false
if [[ -f "${SMOKE_RUN_DIR}/run_status.txt" ]]; then
  state="$(awk -F= '$1 == "state" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
  exit_code="$(awk -F= '$1 == "exit_code" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
  status_run_id="$(awk -F= '$1 == "run_id" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
  if [[ "${state}" == "completed" && "${exit_code}" == "0" && "${status_run_id}" == "${SMOKE_NAME}" ]]; then
    training_complete=true
    TRAINING_STATE="reused_completed"
    TRAINING_EXIT_CODE=0
    echo "[smoke-pipeline] completed training found; skipping train phase: ${SMOKE_RUN_DIR}"
  else
    PLATFORM_EXIT_CODE=3
    AUDIT_STATE="skipped_invalid_training"
    write_pipeline_status "failed" "preflight" "existing run is not cleanly completed"
    echo "[smoke-pipeline:error] existing run is not cleanly completed; refusing audit: ${SMOKE_RUN_DIR}" >&2
    exit 3
  fi
elif [[ -d "${SMOKE_RUN_DIR}" && -n "$(find "${SMOKE_RUN_DIR}" -mindepth 1 -print -quit)" ]]; then
  PLATFORM_EXIT_CODE=3
  AUDIT_STATE="skipped_invalid_training"
  write_pipeline_status "failed" "preflight" "nonempty run lacks run_status.txt"
  echo "[smoke-pipeline:error] nonempty run lacks a completed status: ${SMOKE_RUN_DIR}" >&2
  exit 3
fi

if [[ "${PIPELINE_MODE}" == "fresh" && "${training_complete}" == "true" ]]; then
  PLATFORM_EXIT_CODE=3
  AUDIT_STATE="skipped_fresh_run_exists"
  write_pipeline_status "failed" "preflight" "fresh mode refuses an existing completed run"
  echo "[smoke-pipeline:error] fresh mode requires a new RUN_ID." >&2
  exit 3
fi
if [[ "${PIPELINE_MODE}" == "audit-only" && "${training_complete}" != "true" ]]; then
  PLATFORM_EXIT_CODE=3
  AUDIT_STATE="skipped_training_incomplete"
  write_pipeline_status "failed" "preflight" "audit-only mode requires completed training"
  echo "[smoke-pipeline:error] audit-only mode requires a completed run." >&2
  exit 3
fi

if [[ "${training_complete}" != "true" ]]; then
  CURRENT_PHASE="training"
  TRAINING_STATE="running"
  write_pipeline_status "running" "training" "starting fresh smoke training"
  set +e
  env -u BASH_ENV -u PYTHONHOME -u PYTHONPATH -u PYTHONUSERBASE \
    PYTHON_BIN="${SMOKE_PYTHON_BIN}" \
    PYTHONNOUSERSITE=1 \
    RUN_ID="${SMOKE_NAME}" \
    TARGET3D_EXECUTE=true \
    bash "${SMOKE_TRAIN_SCRIPT}"
  TRAINING_EXIT_CODE=$?
  set -e
  if [[ "${TRAINING_EXIT_CODE}" -ne 0 ]]; then
    TRAINING_STATE="failed"
    AUDIT_STATE="skipped_training_failed"
    PLATFORM_EXIT_CODE="${TRAINING_EXIT_CODE}"
    write_pipeline_status "failed" "training" "train_rc=${TRAINING_EXIT_CODE}"
    echo "[smoke-pipeline:error] training failed rc=${TRAINING_EXIT_CODE}; audit was not run." >&2
    exit "${TRAINING_EXIT_CODE}"
  fi
  TRAINING_STATE="completed"
fi

CURRENT_PHASE="post-training"
for required in \
  "${SMOKE_RUN_DIR}/run_status.txt" \
  "${SMOKE_RUN_DIR}/launcher.log" \
  "${SMOKE_RUN_DIR}/config.yaml" \
  "${SMOKE_EXPECTED_CKPT}" \
  "${SMOKE_TRAINER_STATE}" \
  "${SMOKE_EXPECTED_BASE_CKPT}" \
  "${SMOKE_EXPECTED_REFERENCE_CONFIG}"; do
  if [[ ! -f "${required}" ]]; then
    AUDIT_STATE="skipped_incomplete_training"
    PLATFORM_EXIT_CODE=3
    write_pipeline_status "failed" "post-training" "missing=${required}"
    echo "[smoke-pipeline:error] completed training is missing: ${required}" >&2
    exit 3
  fi
done
state="$(awk -F= '$1 == "state" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
exit_code="$(awk -F= '$1 == "exit_code" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
status_run_id="$(awk -F= '$1 == "run_id" {print $2}' "${SMOKE_RUN_DIR}/run_status.txt")"
if [[ "${state}" != "completed" || "${exit_code}" != "0" || "${status_run_id}" != "${SMOKE_NAME}" ]]; then
  AUDIT_STATE="skipped_invalid_training"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "post-training" "state=${state} exit_code=${exit_code} run_id=${status_run_id}"
  echo "[smoke-pipeline:error] training status is not completed/0 for this RUN_ID." >&2
  exit 3
fi
TRAINER_ERROR_LOG="${STATUS_DIR}/trainer_state_error.log"
set +e
trainer_step="$(env -u PYTHONHOME -u PYTHONPATH -u PYTHONUSERBASE \
  PYTHONNOUSERSITE=1 \
  "${SMOKE_PYTHON_BIN}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["global_step"])' \
  "${SMOKE_TRAINER_STATE}" 2>"${TRAINER_ERROR_LOG}")"
TRAINER_PARSE_RC=$?
set -e
if [[ "${TRAINER_PARSE_RC}" -ne 0 ]]; then
  AUDIT_STATE="skipped_invalid_training"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "post-training" "invalid trainer state rc=${TRAINER_PARSE_RC}"
  echo "[smoke-pipeline:error] could not parse trainer state: ${SMOKE_TRAINER_STATE}" >&2
  exit 3
fi
if [[ "${trainer_step}" != "${SMOKE_EXPECTED_STEPS}" ]]; then
  AUDIT_STATE="skipped_invalid_training"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "post-training" "trainer_step=${trainer_step} expected=${SMOKE_EXPECTED_STEPS}"
  echo "[smoke-pipeline:error] trainer state step mismatch: ${trainer_step}" >&2
  exit 3
fi

CURRENT_PHASE="audit"
ATTEMPT_ROOT="${SMOKE_REPORT_DIR}/pipeline_attempts"
mkdir -p "${ATTEMPT_ROOT}"
if ! ATTEMPT_DIR="$(mktemp -d "${ATTEMPT_ROOT}/attempt-$(date -u '+%Y%m%dT%H%M%SZ')-XXXXXX")"; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "could not create exclusive audit attempt"
  echo "[smoke-pipeline:error] could not create an exclusive audit attempt directory." >&2
  exit 3
fi
ATTEMPT_ID="$(basename "${ATTEMPT_DIR}")"
AUDIT_STATE="running"
write_pipeline_status "running" "audit" "attempt=${ATTEMPT_ID}"
set +e
env \
  -u BASH_ENV \
  -u PYTHONHOME \
  -u PYTHONPATH \
  -u PYTHONUSERBASE \
  -u EXPECTED_STEPS \
  -u RUN_DIR \
  -u REPORT_DIR \
  -u PROOF_CKPT \
  -u BASE_CKPT \
  -u TARGET3D_AUDIT_REPORT_DIR \
  PYTHON_BIN="${SMOKE_PYTHON_BIN}" \
  PYTHONNOUSERSITE=1 \
  TARGET3D_AUDIT_REPORT_DIR="${ATTEMPT_DIR}" \
  RUN_ID="${SMOKE_NAME}" \
  bash "${SMOKE_AUDIT_SCRIPT}" 2>&1 | tee "${ATTEMPT_DIR}/audit_launcher.log"
AUDIT_PIPESTATUS=("${PIPESTATUS[@]}")
STRICT_AUDIT_RC="${AUDIT_PIPESTATUS[0]}"
TEE_RC="${AUDIT_PIPESTATUS[1]}"
set -e
if [[ "${TEE_RC}" -ne 0 ]]; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "audit log tee failed rc=${TEE_RC}"
  echo "[smoke-pipeline:error] could not persist this audit attempt log." >&2
  exit 3
fi

SENTINEL_PATTERN="^\\[${SMOKE_AUDIT_LABEL}\\] (PASS|NO_GO)( |$)"
SENTINEL_COUNT="$(grep -Ec "${SENTINEL_PATTERN}" "${ATTEMPT_DIR}/audit_launcher.log" || true)"
if [[ "${SENTINEL_COUNT}" != "1" ]]; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "expected one ${SMOKE_AUDIT_LABEL} sentinel; found=${SENTINEL_COUNT} rc=${STRICT_AUDIT_RC}"
  echo "[smoke-pipeline:error] strict audit did not emit exactly one top-level terminal sentinel." >&2
  exit 3
fi
SENTINEL_LINE="$(grep -E "${SENTINEL_PATTERN}" "${ATTEMPT_DIR}/audit_launcher.log")"
if [[ "${SENTINEL_LINE}" == "[${SMOKE_AUDIT_LABEL}] PASS"* ]]; then
  AUDIT_SENTINEL_DECISION="GO"
else
  AUDIT_SENTINEL_DECISION="NO_GO"
fi

CLASSIFY_ARGS=()
IFS=',' read -r -a REQUIRED_CHECKS <<< "${SMOKE_REQUIRED_CONTRACT_CHECKS:-}"
for check in "${REQUIRED_CHECKS[@]}"; do
  if [[ -z "${check}" ]]; then
    continue
  fi
  if [[ ! "${check}" =~ ^[A-Za-z0-9_./-]+$ ]]; then
    AUDIT_STATE="failed"
    PLATFORM_EXIT_CODE=3
    write_pipeline_status "failed" "audit" "invalid required check name=${check}"
    echo "[smoke-pipeline:error] invalid required contract check: ${check}" >&2
    exit 3
  fi
  CLASSIFY_ARGS+=(--required-contract-check "${check}")
done
IFS=',' read -r -a SCIENTIFIC_CHECKS <<< "${SMOKE_SCIENTIFIC_CHECKS}"
for check in "${SCIENTIFIC_CHECKS[@]}"; do
  if [[ -z "${check}" || ! "${check}" =~ ^[A-Za-z0-9_/-]+$ ]]; then
    AUDIT_STATE="failed"
    PLATFORM_EXIT_CODE=3
    write_pipeline_status "failed" "audit" "invalid scientific check name=${check}"
    echo "[smoke-pipeline:error] invalid scientific check: ${check}" >&2
    exit 3
  fi
  CLASSIFY_ARGS+=(--scientific-check "${check}")
done

set +e
env -u PYTHONHOME -u PYTHONPATH -u PYTHONUSERBASE \
  PYTHONNOUSERSITE=1 \
  PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}" \
  "${SMOKE_PYTHON_BIN}" "${REPO_ROOT}/scripts/analysis/classify_target3d_smoke_pipeline.py" \
    --training-gates "${ATTEMPT_DIR}/training_gates.json" \
    --frozen-base-hash "${ATTEMPT_DIR}/frozen_base_hash.json" \
    --config-contract "${ATTEMPT_DIR}/config_single_variable.json" \
    --strict-audit-rc "${STRICT_AUDIT_RC}" \
    --audit-sentinel-decision "${AUDIT_SENTINEL_DECISION}" \
    --expected-run-dir "${SMOKE_RUN_DIR}" \
    --expected-steps "${SMOKE_EXPECTED_STEPS}" \
    --expected-base-checkpoint "${SMOKE_EXPECTED_BASE_CKPT}" \
    --expected-proof-checkpoint "${SMOKE_EXPECTED_CKPT}" \
    --expected-candidate-config "${SMOKE_RUN_DIR}/config.yaml" \
    --expected-reference-config "${SMOKE_EXPECTED_REFERENCE_CONFIG}" \
    --expected-method "${SMOKE_EXPECTED_AUDIT_METHOD}" \
    "${CLASSIFY_ARGS[@]}" \
    --output-json "${ATTEMPT_DIR}/pipeline_summary.json" \
    --output-status "${ATTEMPT_DIR}/pipeline_status.txt"
CLASSIFY_RC=$?
set -e
if [[ "${CLASSIFY_RC}" -ne 0 ]]; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "audit_rc=${STRICT_AUDIT_RC} classification_rc=${CLASSIFY_RC} attempt=${ATTEMPT_ID}"
  echo "[smoke-pipeline:error] audit did not produce a valid complete result." >&2
  exit 3
fi

decision="$(awk -F= '$1 == "scientific_decision" {print $2}' "${ATTEMPT_DIR}/pipeline_status.txt")"
if [[ "${decision}" != "GO" && "${decision}" != "NO_GO" ]]; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "invalid classified decision=${decision}"
  echo "[smoke-pipeline:error] classifier returned an invalid decision." >&2
  exit 3
fi
SCIENTIFIC_DECISION="${decision}"
if [[ "${decision}" == "GO" ]]; then
  AUDIT_STATE="go"
else
  AUDIT_STATE="no_go"
fi

# The attempt directory is immutable after this point.  Publish one atomic
# symlink as the authoritative current result instead of copying six files
# independently and risking a cross-attempt mixture.
mkdir -p "${SMOKE_REPORT_DIR}"
LATEST_ATTEMPT_TMP="${SMOKE_REPORT_DIR}/latest_pipeline_attempt.txt.tmp.$$.${RANDOM}"
if ! printf '%s\n' "${ATTEMPT_DIR}" > "${LATEST_ATTEMPT_TMP}" || \
   ! mv "${LATEST_ATTEMPT_TMP}" "${SMOKE_REPORT_DIR}/latest_pipeline_attempt.txt"; then
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "could not publish latest attempt pointer=${ATTEMPT_ID}"
  echo "[smoke-pipeline:error] could not publish latest audit attempt pointer." >&2
  exit 3
fi
LATEST_LINK_TMP="${SMOKE_REPORT_DIR}/.latest_pipeline_attempt.$$.${RANDOM}"
if ! ln -s "${ATTEMPT_DIR}" "${LATEST_LINK_TMP}" || \
   ! mv -Tf "${LATEST_LINK_TMP}" "${SMOKE_REPORT_DIR}/latest_pipeline_attempt"; then
  rm -f "${LATEST_LINK_TMP}"
  AUDIT_STATE="failed"
  PLATFORM_EXIT_CODE=3
  write_pipeline_status "failed" "audit" "could not atomically publish attempt=${ATTEMPT_ID}"
  echo "[smoke-pipeline:error] could not atomically publish latest audit attempt." >&2
  exit 3
fi

if [[ "${decision}" == "NO_GO" && "${STRICT_NO_GO}" == "true" ]]; then
  PLATFORM_EXIT_CODE=2
else
  PLATFORM_EXIT_CODE=0
fi

if [[ -n "${SMOKE_EVAL_SCRIPT:-}" ]]; then
  if [[ "${decision}" == "NO_GO" && "${SMOKE_EVAL_ON_NO_GO:-true}" != "true" ]]; then
    EVAL_STATE="skipped_scientific_no_go"
  else
    CURRENT_PHASE="evaluation"
    EVAL_STATE="running"
    write_pipeline_status "running" "evaluation" \
      "scientific_decision=${decision}; starting checkpoint-bound evaluation"
    set +e
    env \
      -u BASH_ENV \
      -u PYTHONHOME \
      -u PYTHONPATH \
      -u PYTHONUSERBASE \
      PYTHON_BIN="${SMOKE_PYTHON_BIN}" \
      PYTHONNOUSERSITE=1 \
      RUN_ID="${SMOKE_NAME}" \
      TARGET3D_EXECUTE=true \
      bash "${SMOKE_EVAL_SCRIPT}"
    EVAL_EXIT_CODE=$?
    set -e
    if [[ "${EVAL_EXIT_CODE}" -ne 0 ]]; then
      EVAL_STATE="failed"
      PLATFORM_EXIT_CODE="${EVAL_EXIT_CODE}"
      write_pipeline_status "failed" "evaluation" \
        "eval_rc=${EVAL_EXIT_CODE}; checkpoint=${SMOKE_EXPECTED_CKPT}"
      echo "[smoke-pipeline:error] evaluation failed rc=${EVAL_EXIT_CODE}." >&2
      exit "${EVAL_EXIT_CODE}"
    fi
    EVAL_STATE="completed"
  fi
fi
write_pipeline_status "completed" "done" "scientific_decision=${decision} strict_audit_rc=${STRICT_AUDIT_RC} attempt=${ATTEMPT_ID}"
echo "[smoke-pipeline] COMPLETED scientific_decision=${decision} strict_audit_rc=${STRICT_AUDIT_RC} eval_state=${EVAL_STATE} platform_rc=${PLATFORM_EXIT_CODE} attempt=${ATTEMPT_ID}"
exit "${PLATFORM_EXIT_CODE}"
