#!/usr/bin/env bash
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../common.sh
source "${SCRIPT_DIR}/../common.sh"
imagewam_init "${SCRIPT_DIR}/../.."

PYTHON_BIN="${PYTHON_BIN:-/data/user/mask3dimagewam/.target3d_venv/bin/python}"
LIBERO_PLUS_DIR="${LIBERO_PLUS_DIR:-${REPO_ROOT}/third_party/LIBERO-plus}"
LIBERO_PLUS_REPO="${LIBERO_PLUS_REPO:-https://github.com/sylvestf/LIBERO-plus.git}"
LIBERO_PLUS_COMMIT="${LIBERO_PLUS_COMMIT:-4976dc30028e805ff8094b55501d532c48fec182}"
LIBERO_PLUS_PKG_DIR="${LIBERO_PLUS_DIR}/libero/libero"
LIBERO_PLUS_ASSETS_DIR="${LIBERO_PLUS_PKG_DIR}/assets"
LIBERO_PLUS_ASSETS_ZIP="${LIBERO_PLUS_PKG_DIR}/assets.zip"
LIBERO_PLUS_ASSETS_URL="${LIBERO_PLUS_ASSETS_URL:-https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip}"
LIBERO_PLUS_ASSETS_BYTES="${LIBERO_PLUS_ASSETS_BYTES:-6395849578}"
LIBERO_PLUS_NESTED_ASSETS_DIR="${LIBERO_PLUS_PKG_DIR}/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets"
LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${REPO_ROOT}/configs/eval/libero_plus_runtime}"

fail() { echo "[libero-plus-setup:error] $*" >&2; exit 2; }
[[ -x "${PYTHON_BIN}" ]] || fail "missing Python: ${PYTHON_BIN}"

if [[ ! -d "${LIBERO_PLUS_DIR}/.git" ]]; then
  mkdir -p "$(dirname "${LIBERO_PLUS_DIR}")"
  git clone --depth 1 "${LIBERO_PLUS_REPO}" "${LIBERO_PLUS_DIR}"
fi
actual_commit="$(git -c "safe.directory=${LIBERO_PLUS_DIR}" -C "${LIBERO_PLUS_DIR}" rev-parse HEAD)"
[[ "${actual_commit}" == "${LIBERO_PLUS_COMMIT}" ]] \
  || fail "checkout=${actual_commit}, preregistered=${LIBERO_PLUS_COMMIT}"

LIBERO_PLUS_DIR="${LIBERO_PLUS_DIR}" "${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

root = Path(os.environ["LIBERO_PLUS_DIR"])
top_level = root / "libero" / "__init__.py"
if not top_level.exists():
    top_level.write_text(
        '"""Top-level package marker for running LIBERO-Plus from a checkout."""\n',
        encoding="utf-8",
    )

benchmark = root / "libero" / "libero" / "benchmark" / "__init__.py"
original = benchmark.read_text(encoding="utf-8")
text = original
text = text.replace(
    "torch.load(init_states_path)",
    "torch.load(init_states_path, weights_only=False)",
)
if text != original:
    benchmark.write_text(text, encoding="utf-8")

wrapper = root / "libero" / "libero" / "envs" / "env_wrapper.py"
original = wrapper.read_text(encoding="utf-8")
text = original
needle = '    ):\n        if "_view_" in bddl_file_name and "_initstate_" in bddl_file_name:'
replacement = '    ):\n        bddl_file_name = str(bddl_file_name)\n        if "_view_" in bddl_file_name and "_initstate_" in bddl_file_name:'
if needle in text:
    text = text.replace(needle, replacement, 1)
if replacement not in text:
    raise SystemExit(f"failed to apply Path compatibility patch: {wrapper}")
if text != original:
    wrapper.write_text(text, encoding="utf-8")
PY

for library in libOSMesa.so libfontconfig.so libexpat.so libMagickWand; do
  ldconfig -p 2>/dev/null | grep "${library}" >/dev/null \
    || fail "required system library is unavailable: ${library}"
done

"${PYTHON_BIN}" - <<'PY'
import importlib.util
required = ("mujoco", "robosuite", "bddl", "gym", "easydict", "cv2", "skimage", "wand", "yaml")
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"missing Python dependencies: {missing}")
PY

if [[ ! -d "${LIBERO_PLUS_ASSETS_DIR}" ]]; then
  mkdir -p "${LIBERO_PLUS_PKG_DIR}"
  curl -L --fail --retry 8 --retry-all-errors --continue-at - \
    --output "${LIBERO_PLUS_ASSETS_ZIP}" "${LIBERO_PLUS_ASSETS_URL}"
  actual_bytes="$(stat -c '%s' "${LIBERO_PLUS_ASSETS_ZIP}")"
  [[ "${actual_bytes}" -eq "${LIBERO_PLUS_ASSETS_BYTES}" ]] \
    || fail "assets.zip bytes=${actual_bytes}, expected=${LIBERO_PLUS_ASSETS_BYTES}"
  unzip -tq "${LIBERO_PLUS_ASSETS_ZIP}" >/dev/null
  unzip -q -o "${LIBERO_PLUS_ASSETS_ZIP}" -d "${LIBERO_PLUS_PKG_DIR}"
  if [[ ! -d "${LIBERO_PLUS_ASSETS_DIR}" && -d "${LIBERO_PLUS_NESTED_ASSETS_DIR}" ]]; then
    mv "${LIBERO_PLUS_NESTED_ASSETS_DIR}" "${LIBERO_PLUS_ASSETS_DIR}"
  fi
fi

for path in \
  "${LIBERO_PLUS_ASSETS_DIR}/textures" \
  "${LIBERO_PLUS_ASSETS_DIR}/new_objects" \
  "${LIBERO_PLUS_PKG_DIR}/benchmark/task_classification.json" \
  "${LIBERO_CONFIG_PATH}/config.yaml"; do
  [[ -e "${path}" ]] || fail "missing prepared runtime input: ${path}"
done

export LIBERO_CONFIG_PATH
export LIBERO_BENCHMARK_PROVIDER=libero
export PYTHONPATH="${LIBERO_PLUS_DIR}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
"${PYTHON_BIN}" - <<'PY'
import contextlib
import io
from pathlib import Path
import libero.libero
from libero.libero import benchmark

source = Path(libero.libero.__file__).resolve()
expected = Path("third_party/LIBERO-plus/libero/libero/__init__.py").resolve()
if source != expected:
    raise SystemExit(f"loaded the wrong LIBERO package: {source} != {expected}")
with contextlib.redirect_stdout(io.StringIO()):
    counts = {
        name: benchmark.get_benchmark_dict()[name]().n_tasks
        for name in ("libero_10", "libero_goal", "libero_spatial", "libero_object")
    }
if counts != {
    "libero_10": 2519,
    "libero_goal": 2591,
    "libero_spatial": 2402,
    "libero_object": 2518,
}:
    raise SystemExit(f"unexpected LIBERO-Plus task counts: {counts}")
print(f"[libero-plus-setup] package={source}")
print(f"[libero-plus-setup] commit=4976dc30028e805ff8094b55501d532c48fec182 tasks={sum(counts.values())}")
PY
