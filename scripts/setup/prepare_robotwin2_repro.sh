#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${REPO_ROOT}"

export MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/checkpoints}"
export FLUX2_SRC="${FLUX2_SRC:-${REPO_ROOT}/third_party/flux2}"
export FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
export FLUX2_AE_MODEL_PATH="${FLUX2_AE_MODEL_PATH:-${MODEL_ROOT}/flux2/FLUX.2-dev/ae.safetensors}"
export LEROBOT_SRC="${LEROBOT_SRC:-${REPO_ROOT}/third_party/lerobot}"
export LEROBOT_TAG="${LEROBOT_TAG:-v0.4.4}"
export LEROBOT_COMMIT="${LEROBOT_COMMIT:-8fff0fde7c79f23a93d845d1a50e985de01f8b8a}"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/data/robotwin2.0/robotwin_unified}"
export ROBOTWIN_PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${REPO_ROOT}/data/robotwin2.0/imagewam_prepared}"
ROBOTWIN_ROOT="$(readlink -f "${ROBOTWIN_ROOT}")"
ROBOTWIN_PREP_ROOT="$(readlink -f "${ROBOTWIN_PREP_ROOT}")"
export ROBOTWIN_ROOT ROBOTWIN_PREP_ROOT
export ACTION_INIT="${ACTION_INIT:-${MODEL_ROOT}/action_dit_flux2_4b_robotwin_init.pt}"
export PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${REPO_ROOT}/src:${LEROBOT_SRC}/src:${FLUX2_SRC}/src:${FLUX2_SRC}${PYTHONPATH:+:${PYTHONPATH}}"

if [ ! -d "${LEROBOT_SRC}/.git" ]; then
  git clone --depth 1 --branch "${LEROBOT_TAG}" \
    https://github.com/huggingface/lerobot.git "${LEROBOT_SRC}"
fi
ACTUAL_LEROBOT_COMMIT="$(git -C "${LEROBOT_SRC}" rev-parse HEAD)"
if [ "${ACTUAL_LEROBOT_COMMIT}" != "${LEROBOT_COMMIT}" ]; then
  echo "LeRobot revision mismatch." >&2
  echo "expected=${LEROBOT_COMMIT}" >&2
  echo "actual=${ACTUAL_LEROBOT_COMMIT}" >&2
  exit 2
fi

for required_path in \
  "${ROBOTWIN_ROOT}/meta/info.json" \
  "${ROBOTWIN_ROOT}/meta/tasks.parquet" \
  "${ROBOTWIN_ROOT}/meta/episodes/chunk-000/file-000.parquet" \
  "${FLUX2_MODEL_PATH}" \
  "${FLUX2_AE_MODEL_PATH}"; do
  if [ ! -f "${required_path}" ]; then
    echo "Missing required file: ${required_path}" >&2
    exit 2
  fi
done

"${PYTHON_BIN}" - <<'PY'
import pyarrow
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

print(f"torch={torch.__version__}")
print(f"pyarrow={pyarrow.__version__}")
print(f"lerobot_dataset={LeRobotDataset.__module__}")
PY

"${PYTHON_BIN}" scripts/data/prepare_robotwin2_imagewam.py \
  --dataset-root "${ROBOTWIN_ROOT}" \
  --output-dir "${ROBOTWIN_PREP_ROOT}" \
  --protocol clean \
  --qwen-context-len 512

if [ "${BUILD_ACTION_INIT:-true}" = "true" ] && [ ! -f "${ACTION_INIT}" ]; then
  "${PYTHON_BIN}" scripts/flux2/preprocess_action_dit_flux2.py \
    --model-config configs/model/imagewam_flux2_klein_4b_base.yaml \
    --flux2-src-path "${FLUX2_SRC}" \
    --flux2-model-path "${FLUX2_MODEL_PATH}" \
    --variant klein-base-4b \
    --action-dim 14 \
    --output "${ACTION_INIT}" \
    --apply-alpha-scaling true
fi

echo "[ready] RoboTwin training prerequisites prepared."
echo "[ready] dataset=${ROBOTWIN_ROOT}"
echo "[ready] metadata=${ROBOTWIN_PREP_ROOT}/preparation_clean.json"
echo "[ready] action_init=${ACTION_INIT}"
echo "[next] The 8-GPU training wrapper will create/validate the compact Qwen3 cache, then train."
