#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_PYTHON="${REPO_ROOT}/../.target3d_venv/bin/python"
if [[ ! -x "${DEFAULT_PYTHON}" ]]; then
  DEFAULT_PYTHON="python"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
PAIR_ACTION="${PAIR_ACTION:-preflight}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/artifacts/geobind/robotwin_role_pairs_v2}"


SEEDS="${SEEDS:-0:100}"
TARGET_SUCCESSFUL_SEEDS_PER_TASK="${TARGET_SUCCESSFUL_SEEDS_PER_TASK:-20}"
TASKS="${TASKS:-beat_block_hammer,handover_block,place_cans_plasticbox,put_object_cabinet}"
INCLUDE_MIRROR_STRESS="${INCLUDE_MIRROR_STRESS:-1}"
DEVELOPMENT_RETRY_TERMINAL_FAILURES="${DEVELOPMENT_RETRY_TERMINAL_FAILURES:-0}"

EXTRA_COLLECT_ARGS=()
TASK_ARGS=()
IFS=',' read -r -a TASK_ARRAY <<< "${TASKS}"
if [[ "${#TASK_ARRAY[@]}" -eq 0 ]]; then
  echo "TASKS must contain at least one comma-separated registered task" >&2
  exit 2
fi
for task_name in "${TASK_ARRAY[@]}"; do
  case "${task_name}" in
    beat_block_hammer|handover_block|place_cans_plasticbox|put_object_cabinet|scan_object)
      TASK_ARGS+=(--task "${task_name}")
      ;;
    *)
      echo "Unknown GeoBind task in TASKS: ${task_name}" >&2
      exit 2
      ;;
  esac
done
case "${INCLUDE_MIRROR_STRESS}" in
  1|true|TRUE) ;;
  0|false|FALSE) EXTRA_COLLECT_ARGS+=(--skip-mirror-stress) ;;
  *) echo "INCLUDE_MIRROR_STRESS must be 0/1, got ${INCLUDE_MIRROR_STRESS}" >&2; exit 2 ;;
esac
case "${DEVELOPMENT_RETRY_TERMINAL_FAILURES}" in
  0|false|FALSE) ;;
  1|true|TRUE) EXTRA_COLLECT_ARGS+=(--development-retry-terminal-failures) ;;
  *) echo "DEVELOPMENT_RETRY_TERMINAL_FAILURES must be 0/1" >&2; exit 2 ;;
esac

# RoboTwin's upstream pkl2hdf5 helper invokes the literal command ``ffmpeg``.
# Prefer an existing executable on PATH; otherwise ask the active Python's
# pinned imageio-ffmpeg package for its bundled binary.  Validate the result
# before changing PATH so collection cannot fail only after a successful plan.
FFMPEG_BIN="${ROBOTWIN_FFMPEG_BIN:-}"
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$(command -v ffmpeg || true)"
fi
if [[ -z "${FFMPEG_BIN}" ]]; then
  FFMPEG_BIN="$("${PYTHON_BIN}" - <<'PY'
try:
    import imageio_ffmpeg
except Exception as error:
    raise SystemExit(f"cannot import imageio_ffmpeg: {error}")
print(imageio_ffmpeg.get_ffmpeg_exe())
PY
)"
fi
if [[ "${FFMPEG_BIN}" != /* || "${FFMPEG_BIN}" == *:* || "${FFMPEG_BIN}" == *$'\n'* ]]; then
  echo "Invalid ffmpeg path: ${FFMPEG_BIN}" >&2
  exit 2
fi
FFMPEG_BIN="$(readlink -f -- "${FFMPEG_BIN}")"
if [[ ! -f "${FFMPEG_BIN}" || ! -x "${FFMPEG_BIN}" ]]; then
  echo "ffmpeg is not an executable regular file: ${FFMPEG_BIN}" >&2
  exit 2
fi
if ! "${FFMPEG_BIN}" -version >/dev/null 2>&1; then
  echo "ffmpeg failed its version probe: ${FFMPEG_BIN}" >&2
  exit 2
fi
# imageio-ffmpeg's bundled binary is version-suffixed, whereas upstream
# RoboTwin invokes the literal executable name ``ffmpeg``.  Materialize only
# a private symlink with that name; never rename or modify the package file.
FFMPEG_DIR="$(dirname -- "${FFMPEG_BIN}")"
if [[ "$(basename -- "${FFMPEG_BIN}")" != "ffmpeg" ]]; then
  FFMPEG_SHIM_DIR="${ROBOTWIN_FFMPEG_SHIM_DIR:-${REPO_ROOT}/artifacts/runtime/robotwin_ffmpeg/bin}"
  if [[ "${FFMPEG_SHIM_DIR}" != /* || "${FFMPEG_SHIM_DIR}" == *:* || "${FFMPEG_SHIM_DIR}" == *$'\n'* ]]; then
    echo "Invalid ffmpeg shim directory: ${FFMPEG_SHIM_DIR}" >&2
    exit 2
  fi
  mkdir -p "${FFMPEG_SHIM_DIR}"
  FFMPEG_SHIM="${FFMPEG_SHIM_DIR}/ffmpeg"
  if [[ ! -e "${FFMPEG_SHIM}" && ! -L "${FFMPEG_SHIM}" ]]; then
    if ! ln -s -- "${FFMPEG_BIN}" "${FFMPEG_SHIM}" 2>/dev/null; then
      # Another concurrent wrapper may have created the same shim.
      [[ -e "${FFMPEG_SHIM}" || -L "${FFMPEG_SHIM}" ]] || exit 2
    fi
  fi
  if [[ ! -L "${FFMPEG_SHIM}" || "$(readlink -f -- "${FFMPEG_SHIM}")" != "${FFMPEG_BIN}" ]]; then
    echo "Refusing conflicting ffmpeg shim: ${FFMPEG_SHIM}" >&2
    exit 2
  fi
  FFMPEG_DIR="${FFMPEG_SHIM_DIR}"
fi
export PATH="${FFMPEG_DIR}:${PATH}"
export IMAGEIO_FFMPEG_EXE="${FFMPEG_BIN}"
echo "[geobind-pair] ffmpeg_source=${FFMPEG_BIN} command=$(command -v ffmpeg)"

cd "${REPO_ROOT}"

case "${PAIR_ACTION}" in
  preflight)
    exec "${PYTHON_BIN}" scripts/data/generate_robotwin2_matched_interventions.py \
      --output-dir "${OUTPUT_DIR}" \
      "${TASK_ARGS[@]}" \
      --preflight-only
    ;;
  collect)
    exec "${PYTHON_BIN}" scripts/data/generate_robotwin2_matched_interventions.py \
      --output-dir "${OUTPUT_DIR}" \
      "${TASK_ARGS[@]}" \
      --seed "${SEEDS}" \
      --target-successful-seeds-per-task "${TARGET_SUCCESSFUL_SEEDS_PER_TASK}" \
      "${EXTRA_COLLECT_ARGS[@]}"
    ;;
  *)
    echo "PAIR_ACTION must be preflight or collect, got ${PAIR_ACTION}" >&2
    exit 2
    ;;
esac
