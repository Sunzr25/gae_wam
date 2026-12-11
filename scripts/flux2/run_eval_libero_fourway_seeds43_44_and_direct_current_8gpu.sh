#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUM_GPUS="${NUM_GPUS:-8}"
PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-false}"

case "${PREFLIGHT_ONLY}" in
  true|false) ;;
  *) echo "[libero-fourway-three-seed:error] PREFLIGHT_ONLY must be true or false" >&2; exit 2 ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || {
  echo "[libero-fourway-three-seed:error] NUM_GPUS must be 8" >&2
  exit 2
}

for eval_seed in 43 44; do
  echo "[libero-fourway-three-seed] starting evaluation_seed=${eval_seed}"
  env \
    NUM_GPUS="${NUM_GPUS}" \
    PREFLIGHT_ONLY="${PREFLIGHT_ONLY}" \
    ALT_EVAL_SEED="${eval_seed}" \
    bash "${SCRIPT_DIR}/run_eval_libero_fourway_altseed_and_direct_current_8gpu.sh"
  echo "[libero-fourway-three-seed] completed evaluation_seed=${eval_seed}"
done

if [[ "${PREFLIGHT_ONLY}" == true ]]; then
  echo "[libero-fourway-three-seed] preflight PASS; no rollout started"
else
  echo "[libero-fourway-three-seed] all requested evaluation seeds complete: 42,43,44"
fi
