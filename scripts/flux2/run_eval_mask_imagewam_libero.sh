#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."
imagewam_require_env DATA_ROOT

export TASK="${TASK:-libero_flux2_klein_4b_mask_imagewam}"
export QWEN_CONTEXT_LEN=512
export QWEN_CACHE_DIR="${QWEN_CACHE_DIR:-${DATA_ROOT}/flux2_qwen3_cache_4b_len512}"

MASK_PROVIDER="${MASK_PROVIDER:-none}"
if [ "${MASK_PROVIDER}" != "none" ] && [ "${MASK_PROVIDER}" != "libero_oracle" ]; then
  echo "MASK_PROVIDER must be none or libero_oracle, got ${MASK_PROVIDER}." >&2
  exit 2
fi

bash "${SCRIPT_DIR}/run_eval_flux2_libero.sh" \
  "EVALUATION.mask_provider=${MASK_PROVIDER}" \
  "$@"
