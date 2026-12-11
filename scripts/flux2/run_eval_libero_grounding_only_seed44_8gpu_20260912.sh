#!/usr/bin/env bash


set -euo pipefail
umask 022
TASK_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-preflight}"
if [[ $# -gt 1 ]]; then
  echo 'Usage: bash launcher.sh [preflight|run]' >&2
  exit 2
fi
LAUNCHER="$TASK_REPO/scripts/flux2/run_eval_libero_grounding_only_seeds42_43_44_8gpu.sh"
case "$MODE" in
  preflight)
    exec bash "$LAUNCHER" preflight 44 both
    ;;
  run)
    echo '[resume] Grounding-only eval seed 44 only; completed results are reused.'
    exec bash "$LAUNCHER" run 44 both --resume
    ;;
  *)
    echo 'Usage: bash launcher.sh [preflight|run]' >&2
    exit 2
    ;;
esac
