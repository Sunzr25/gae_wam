#!/usr/bin/env bash


target3d_init() {
  local default_root="$1"
  local -a names=(
    REPO_ROOT DATA_ROOT OUTPUT_ROOT MODEL_ROOT PYTHON_BIN
    FLUX2_SRC FLUX2_MODEL_PATH FLUX2_AE_MODEL_PATH FLUX2_QWEN3_MODEL_SPEC
    ACTION_INIT QWEN_CACHE_DIR MASK_SIDECAR_DIR GEOMETRY_SIDECAR_DIR
    PRETRAINED_NORM_STATS REQUIRE_PSEUDO_DEPTH
    LIBERO_SPATIAL_DIR LIBERO_OBJECT_DIR LIBERO_GOAL_DIR LIBERO_10_DIR
    ROBOTWIN_ROOT NONIDLE_FILTER_PATH
  )
  local -A was_set=()
  local -A caller_value=()
  local name
  for name in "${names[@]}"; do
    if [[ -v "${name}" ]]; then
      was_set["${name}"]=1
      caller_value["${name}"]="${!name}"
    fi
  done
  imagewam_init "${default_root}"

  for name in "${names[@]}"; do
    if [[ -n "${was_set[${name}]:-}" ]]; then
      printf -v "${name}" '%s' "${caller_value[${name}]}"
      export "${name}"
    fi
  done
}

target3d_die() {
  echo "[target3d:error] $*" >&2
  return 2
}

target3d_is_true() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

target3d_require_file() {
  local name="$1"
  local path="${!name:-}"
  [ -n "${path}" ] || target3d_die "Missing required environment variable: ${name}" || return
  [ -f "${path}" ] || target3d_die "${name} is not a file: ${path}" || return
}

target3d_require_dir() {
  local name="$1"
  local path="${!name:-}"
  [ -n "${path}" ] || target3d_die "Missing required environment variable: ${name}" || return
  [ -d "${path}" ] || target3d_die "${name} is not a directory: ${path}" || return
}

target3d_resolve_python() {
  local candidate=""
  local source_name=""
  if [ -n "${PREFLIGHT_PYTHON:-}" ]; then
    candidate="${PREFLIGHT_PYTHON}"
    source_name="PREFLIGHT_PYTHON"
  elif [ -n "${PYTHON_BIN:-}" ]; then
    candidate="${PYTHON_BIN}"
    source_name="PYTHON_BIN"
  elif command -v python >/dev/null 2>&1; then
    candidate="$(command -v python)"
    source_name="PATH"
  fi
  if [ -z "${candidate}" ]; then
    target3d_die \
      "No Python interpreter found. Set PYTHON_BIN to the training environment's bin/python." || return
  fi
  if [ ! -x "${candidate}" ]; then
    target3d_die \
      "${source_name} is not executable: ${candidate}. Activate/recreate the training environment or override PYTHON_BIN." || return
  fi
  printf '%s\n' "${candidate}"
}

target3d_training_environment_preflight() {
  if target3d_is_true "${SKIP_TRAIN_ENV_PREFLIGHT:-false}"; then
    echo "[target3d:warning] Training environment check was explicitly skipped." >&2
    return 0
  fi
  local python_bin
  python_bin="$(target3d_resolve_python)" || return
  local module_report
  if ! module_report="$(
    "${python_bin}" - <<'PY'
import importlib.util

required = (
    "torch",
    "torchvision",
    "accelerate",
    "deepspeed",
    "hydra",
    "omegaconf",
    "safetensors",
    "transformers",
    "yaml",
    "numpy",
)
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print(",".join(missing))
    raise SystemExit(1)
print("ok")
PY
  )"; then
    target3d_die \
      "Python environment ${python_bin} is missing training modules: ${module_report}. Install the project training environment before launching." || return
  fi
  local env_bin
  env_bin="$(dirname "${python_bin}")"
  if [ ! -x "${env_bin}/accelerate" ] && ! command -v accelerate >/dev/null 2>&1; then
    target3d_die \
      "Accelerate CLI is unavailable for ${python_bin}. Expected ${env_bin}/accelerate or an accelerate executable on PATH." || return
  fi
  TARGET3D_RESOLVED_PYTHON="${python_bin}"
  TARGET3D_RESOLVED_ENV_BIN="${env_bin}"
  export TARGET3D_RESOLVED_PYTHON TARGET3D_RESOLVED_ENV_BIN
  echo "[target3d:python] interpreter=${python_bin} modules=${module_report}"
}

target3d_gpu_count() {
  if [ -n "${PREFLIGHT_GPU_COUNT:-}" ]; then
    printf '%s\n' "${PREFLIGHT_GPU_COUNT}"
    return 0
  fi
  if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "${CUDA_VISIBLE_DEVICES}" != "-1" ]; then
    awk -F, '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}"
    return 0
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L 2>/dev/null | awk 'END {print NR + 0}'
    return 0
  fi
  printf '0\n'
}

target3d_print_command() {
  printf '+ '
  printf '%q ' "$@"
  printf '\n'
}

target3d_run_or_plan() {
  local label="$1"
  shift
  if target3d_is_true "${TARGET3D_EXECUTE:-false}"; then
    if target3d_is_true "${PREFLIGHT_ONLY:-false}" ||
       target3d_is_true "${DRY_RUN:-false}"; then
      echo "[target3d:preflight-only] ${label}; command was not started."
      target3d_print_command "$@"
      return 0
    fi
    echo "[target3d:execute] ${label}"
    "$@"
  else
    echo "[target3d:plan] ${label}; set TARGET3D_EXECUTE=true to start it explicitly."
    target3d_print_command "$@"
  fi
}

target3d_validate_sidecars() {
  local expected_cameras="$1"
  local python_bin="${PREFLIGHT_PYTHON:-${PYTHON_BIN:-python}}"
  "${python_bin}" - \
    "${MASK_SIDECAR_DIR}" \
    "${GEOMETRY_SIDECAR_DIR}" \
    "${expected_cameras}" \
    "${REQUIRE_PSEUDO_DEPTH:-true}" <<'PY' || return 2
import json
import pathlib
import sys
import numpy as np

mask_root = pathlib.Path(sys.argv[1])
geometry_root = pathlib.Path(sys.argv[2])
expected_cameras = int(sys.argv[3])
require_pseudo = sys.argv[4].lower() in {"1", "true", "yes", "on"}


def load_manifest(root, expected_format):
    path = root / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"[target3d:error] Missing manifest: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    expected_formats = (
        tuple(expected_format)
        if isinstance(expected_format, (list, tuple))
        else (expected_format,)
    )
    if value.get("format") not in expected_formats:
        raise SystemExit(
            f"[target3d:error] {path} format={value.get('format')!r}; "
            f"expected one of {expected_formats!r}"
        )
    if value.get("status", "complete") != "complete":
        raise SystemExit(f"[target3d:error] Incomplete sidecar: {path}")
    if int(value.get("num_cameras", -1)) != expected_cameras:
        raise SystemExit(
            f"[target3d:error] {path} has {value.get('num_cameras')} cameras; "
            f"expected {expected_cameras}"
        )
    files = value.get("files")
    if not isinstance(files, dict):
        raise SystemExit(f"[target3d:error] Missing files map: {path}")
    for name, relative in files.items():
        if not (root / relative).is_file():
            raise SystemExit(f"[target3d:error] Missing {name} array: {root / relative}")
    return value


mask = load_manifest(mask_root, ("packed_frames_v1", "packed_frames_subset_v1"))
geometry = load_manifest(geometry_root, "target_geometry_v1")
for name in ("masks", "valid", "confidence", "episode_starts", "episode_ends"):
    if name not in mask["files"]:
        raise SystemExit(f"[target3d:error] Mask manifest missing files.{name}")
if mask.get("format") == "packed_frames_subset_v1":
    for name in ("source_frame_indices", "episode_coverage"):
        if name not in mask["files"]:
            raise SystemExit(f"[target3d:error] Subset mask manifest missing files.{name}")
for name in ("intrinsics", "world_to_camera", "view_valid"):
    if name not in geometry["files"]:
        raise SystemExit(f"[target3d:error] Geometry manifest missing files.{name}")
if require_pseudo:
    for name in ("pseudo_depth", "pseudo_depth_valid"):
        if name not in geometry["files"]:
            raise SystemExit(f"[target3d:error] Geometry manifest missing files.{name}")
if int(mask.get("num_frames", -1)) != int(geometry.get("num_frames", -2)):
    raise SystemExit(
        "[target3d:error] Mask/geometry num_frames differ: "
        f"{mask.get('num_frames')} != {geometry.get('num_frames')}"
    )
if tuple(mask.get("observation_offsets", [0, 16])) != tuple(
    geometry.get("observation_offsets", [])
):
    raise SystemExit("[target3d:error] Mask/geometry observation_offsets differ")
if mask.get("format") == "packed_frames_subset_v1":
    mask_episode_coverage = np.load(
        mask_root / mask["files"]["episode_coverage"], mmap_mode="r"
    )
    geometry_coverage_name = geometry["files"].get("episode_geometry_valid")
    if geometry_coverage_name is None:
        raise SystemExit(
            "[target3d:error] Subset masks require geometry files.episode_geometry_valid"
        )
    geometry_episode_coverage = np.load(
        geometry_root / geometry_coverage_name, mmap_mode="r"
    )
    if not np.array_equal(mask_episode_coverage, geometry_episode_coverage):
        raise SystemExit(
            "[target3d:error] Mask and geometry episode coverage differ"
        )
    starts = np.load(mask_root / mask["files"]["episode_starts"], mmap_mode="r")
    ends = np.load(mask_root / mask["files"]["episode_ends"], mmap_mode="r")
    source = np.load(
        mask_root / mask["files"]["source_frame_indices"], mmap_mode="r"
    )
    expected_count = int((ends[mask_episode_coverage] - starts[mask_episode_coverage]).sum())
    if len(source) != expected_count or int(mask.get("num_stored_frames", -1)) != expected_count:
        raise SystemExit(
            "[target3d:error] Subset mask stored-frame count does not match episode coverage"
        )
print(
    "[target3d:sidecars] "
    f"frames={geometry['num_frames']} cameras={expected_cameras} "
    f"pseudo_depth={'yes' if 'pseudo_depth' in geometry['files'] else 'no'}"
)
PY
}

target3d_preflight() {
  local suite="$1"
  local expected_gpus="$2"
  local expected_cameras
  case "${suite}" in
    libero) expected_cameras=2 ;;
    robotwin) expected_cameras=3 ;;
    *) target3d_die "Unknown suite: ${suite}" || return ;;
  esac

  target3d_require_dir FLUX2_SRC
  target3d_require_file FLUX2_MODEL_PATH
  target3d_require_file FLUX2_AE_MODEL_PATH
  target3d_require_file ACTION_INIT
  target3d_require_dir QWEN_CACHE_DIR
  target3d_require_dir MASK_SIDECAR_DIR
  target3d_require_dir GEOMETRY_SIDECAR_DIR
  if [ -n "${PRETRAINED_NORM_STATS:-}" ] &&
     [ "${PRETRAINED_NORM_STATS}" != "none" ]; then
    target3d_require_file PRETRAINED_NORM_STATS
    echo "[target3d:norm-stats] reuse=${PRETRAINED_NORM_STATS}"
  else
    echo "[target3d:norm-stats] reuse=disabled; dataset stats will be computed."
  fi
  if [ -n "${RESUME:-}" ] && [ "${RESUME}" != "null" ] && [ ! -e "${RESUME}" ]; then
    target3d_die "RESUME does not exist: ${RESUME}" || return
  fi

  local cache_count
  cache_count="$(
    find "${QWEN_CACHE_DIR}" -type f -name '*.qwen3_flux2_len512.pt' -print 2>/dev/null |
      awk 'END {print NR + 0}'
  )"
  local cache_min="${QWEN_CACHE_MIN_FILES:-1}"
  if [ "${cache_count}" -lt "${cache_min}" ]; then
    target3d_die \
      "Qwen cache has ${cache_count} files; expected at least ${cache_min}: ${QWEN_CACHE_DIR}" || return
  fi
  echo "[target3d:qwen] files=${cache_count} minimum=${cache_min}"

  target3d_validate_sidecars "${expected_cameras}"
  echo "[target3d:pseudo-depth] required=${REQUIRE_PSEUDO_DEPTH:-true}"
  target3d_training_environment_preflight

  local actual_gpus
  actual_gpus="$(target3d_gpu_count)"
  echo "[target3d:gpus] visible=${actual_gpus} expected=${expected_gpus}"
  if [ "${actual_gpus}" -ne "${expected_gpus}" ]; then
    if target3d_is_true "${TARGET3D_EXECUTE:-false}" ||
       target3d_is_true "${STRICT_PREFLIGHT:-false}"; then
      target3d_die "Expected ${expected_gpus} visible GPUs, got ${actual_gpus}" || return
    fi
    echo "[target3d:warning] GPU mismatch is tolerated only while printing the plan." >&2
  fi
}

target3d_train() {
  local suite="$1"
  local task="$2"
  local gpu_count="$3"
  local run_id="$4"
  local seed="$5"
  local max_steps="$6"
  shift 6

  local output_dir="${OUTPUT_ROOT}/target3d/${suite}/${run_id}"
  local resume_value="${RESUME:-null}"
  local zero_stage="${ZERO_STAGE:-1}"
  local qwen_model="${FLUX2_QWEN3_MODEL_SPEC:-Qwen/Qwen3-4B}"
  local -a overrides=(
    "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
    "data.train.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
    "data.train.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
    "model.flux2_model_path=${FLUX2_MODEL_PATH}"
    "model.ae_model_path=${FLUX2_AE_MODEL_PATH}"
    "model.qwen3_model_spec=${qwen_model}"
    "model.action_dit_pretrained_path=${ACTION_INIT}"
    "max_steps=${max_steps}"
    "seed=${seed}"
    "resume=${resume_value}"
    "output_dir=${output_dir}"
    "wandb.name=${run_id}"
    "wandb.group=${EXPERIMENT_GROUP:-target3d-${suite}}"
  )

  if [ "${suite}" = "libero" ]; then
    overrides+=(
      "data.train.dataset_dirs=[${LIBERO_SPATIAL_DIR},${LIBERO_OBJECT_DIR},${LIBERO_GOAL_DIR},${LIBERO_10_DIR}]"
    )
  else
    overrides+=(
      "data.train.dataset_dirs=[${ROBOTWIN_ROOT}]"
      "data.val.dataset_dirs=[${ROBOTWIN_ROOT}]"
      "data.train.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      "data.val.qwen_text_cache_dir=${QWEN_CACHE_DIR}"
      "data.val.processor.mask_sidecar_dir=${MASK_SIDECAR_DIR}"
      "data.val.processor.geometry_sidecar_dir=${GEOMETRY_SIDECAR_DIR}"
    )
    if [ -n "${NONIDLE_FILTER_PATH:-}" ]; then
      overrides+=(
        "data.train.nonidle_filter_path=${NONIDLE_FILTER_PATH}"
        "data.val.nonidle_filter_path=${NONIDLE_FILTER_PATH}"
      )
    fi
  fi
  if [ -n "${PRETRAINED_NORM_STATS:-}" ] &&
     [ "${PRETRAINED_NORM_STATS}" != "none" ]; then
    overrides+=("data.train.pretrained_norm_stats=${PRETRAINED_NORM_STATS}")
    if [ "${suite}" = "robotwin" ]; then
      overrides+=("data.val.pretrained_norm_stats=${PRETRAINED_NORM_STATS}")
    fi
  fi
  overrides+=("$@")

  local -a command=(
    env
    "PATH=${TARGET3D_RESOLVED_ENV_BIN:-$(dirname "${PYTHON_BIN:-$(command -v python)}")}:${PATH}"
    "PYTHON_BIN=${TARGET3D_RESOLVED_PYTHON:-${PYTHON_BIN:-$(command -v python)}}"
    "RUN_ID=${run_id}"
    "TASK=${task}"
    "ZERO_STAGE=${zero_stage}"
    bash scripts/flux2/train_flux2_klein_imagewam.sh "${gpu_count}"
    "${overrides[@]}"
  )
  target3d_run_or_plan "${suite}/${run_id}" "${command[@]}"
}

target3d_suite_paths_preflight() {
  local suite="$1"
  if [ -z "${OUTPUT_ROOT:-}" ]; then
    target3d_die "Missing required environment variable: OUTPUT_ROOT" || return
  fi
  case "${suite}" in
    libero)
      target3d_require_dir LIBERO_SPATIAL_DIR
      target3d_require_dir LIBERO_OBJECT_DIR
      target3d_require_dir LIBERO_GOAL_DIR
      target3d_require_dir LIBERO_10_DIR
      ;;
    robotwin)
      target3d_require_dir ROBOTWIN_ROOT
      if [ -n "${NONIDLE_FILTER_PATH:-}" ]; then
        target3d_require_file NONIDLE_FILTER_PATH
      else
        echo "[target3d:nonidle] disabled; using all frames in selected episodes."
      fi
      ;;
    *) target3d_die "Unknown suite: ${suite}" || return ;;
  esac
}
