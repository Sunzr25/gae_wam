#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_ID="${RUN_ID:-target3d-v51-residual-identity-smoke1000-libero-seed42-r1}"
export EXPECTED_STEPS="${EXPECTED_STEPS:-1000}"

exec bash "${SCRIPT_DIR}/run_audit_target3d_v51_residual_libero.sh" "$@"
