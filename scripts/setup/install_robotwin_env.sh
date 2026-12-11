#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."
ROBOTWIN_DIR="${ROBOTWIN_DIR:-${REPO_ROOT}/third_party/RoboTwin}"
source ${REPO_ROOT}/.venv/bin/activate


# if [ -n "${NVIDIA_RUNFILE}" ]; then
#   imagewam_run sh "${NVIDIA_RUNFILE}" --accept-license --no-questions --ui=none --no-kernel-module --no-drm --no-nvidia-modprobe
# fi


imagewam_require_env ROBOTWIN_DIR

(cd "${ROBOTWIN_DIR}" && imagewam_run bash script/_install_uv.sh)

(cd "${ROBOTWIN_DIR}" && imagewam_run bash script/_download_assets.sh)
