#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SAM3_REPO="${SAM3_REPO:-${REPO_ROOT}/../third_party/sam3}"
SAM3_ENV="${SAM3_ENV:-${REPO_ROOT}/../envs/sam3}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"

if [ ! -f "${SAM3_REPO}/pyproject.toml" ]; then
  echo "SAM 3 repository not found: ${SAM3_REPO}" >&2
  exit 2
fi

source /opt/conda/etc/profile.d/conda.sh
if [[ "${SAM3_ENV}" == */* ]]; then
  if [ ! -x "${SAM3_ENV}/bin/python" ]; then
    conda create -y -p "${SAM3_ENV}" python=3.12
  fi
else
  if ! conda env list | awk '{print $1}' | grep -qx "${SAM3_ENV}"; then
    conda create -y -n "${SAM3_ENV}" python=3.12
  fi
fi
conda activate "${SAM3_ENV}"
python -m pip install --upgrade pip
python -m pip install "setuptools<81"
python -m pip install torch==2.10.0 torchvision --index-url "${TORCH_INDEX_URL}"
python -m pip install -e "${SAM3_REPO}"
python -m pip install \
  "numpy>=1.26,<2" \
  einops \
  pycocotools \
  decord \
  "av>=14,<17" \
  "pandas>=2.2,<3" \
  "pyarrow>=15,<22" \
  "h5py>=3.10,<4" \
  Pillow \
  psutil \
  "opencv-python-headless==4.11.0.86"

python -m pip install --force-reinstall "numpy>=1.26,<2"

python - <<'PY'
import torch
import sam3

print("sam3_import=ok")
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
assert torch.cuda.is_available(), "CUDA is not available in the SAM 3 environment"
x = torch.ones(1, device="cuda")
print(f"gpu={torch.cuda.get_device_name()} cuda_tensor={x.item()}")
PY

echo "SAM 3 environment is ready: ${SAM3_ENV}"
