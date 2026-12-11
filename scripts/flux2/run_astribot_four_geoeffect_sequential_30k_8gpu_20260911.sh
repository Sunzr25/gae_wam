#!/usr/bin/env bash


set -euo pipefail
umask 022
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${SCRIPT_DIR}/run_astribot_four_single_30k_8gpu_20260910.sh"
MODE="${1:-train}"
case "${MODE}" in train|preflight) ;; *)
  echo 'Usage: bash run_astribot_four_geoeffect_sequential_30k_8gpu_20260911.sh [train|preflight]' >&2
  exit 2 ;;
esac
TASKS=(basketball fold_towel penholder pack_gift)


for task in "${TASKS[@]}"; do
  echo "[sequence/preflight] ${task}: GeoEffect 2D+3D, 30000 optimizer steps"
  bash "${LAUNCHER}" "${task}" geoeffect preflight
done
if [[ "${MODE}" == preflight ]]; then
  echo '[sequence] All four CPU preflights passed. No GPU training started.'
  exit 0
fi

for task in "${TASKS[@]}"; do
  echo "[sequence/start] $(date -u +%FT%TZ) ${task}"
  if bash "${LAUNCHER}" "${task}" geoeffect train; then
    echo "[sequence/done] $(date -u +%FT%TZ) ${task}"
  else
    status=$?
    echo "[sequence/failed] ${task}, exit=${status}. Stopping; later tasks were not started." >&2
    exit "${status}"
  fi
done
echo '[sequence] Completed basketball -> fold_towel -> penholder -> pack_gift, 30000 steps each.'
