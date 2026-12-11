#!/usr/bin/env bash
set -euo pipefail


REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEFAULT_PYTHON="${REPO_ROOT}/../.target3d_venv/bin/python"
if [[ ! -x "${DEFAULT_PYTHON}" ]]; then
  DEFAULT_PYTHON="python"
fi
PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
CONTROL_PYTHON_BIN="${CONTROL_PYTHON_BIN:-${PYTHON_BIN}}"

PAIR_ROOT="${PAIR_ROOT:-${REPO_ROOT}/artifacts/geobind/robotwin_role_pairs_real_smoke_seed1_20260809}"
PAIR_MANIFEST_NAME="${PAIR_MANIFEST_NAME:-pair_manifest.rebuilt_v2.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/artifacts/geobind/real_cache_dev_smoke_seed1_rebuilt_v2}"
CACHE_SCOPE="${CACHE_SCOPE:-one_row}"

IMAGEWAM_ROOT="${IMAGEWAM_ROOT:-/data/user/gae_wam/ImageWAM}"
RELEASE_ROOT="${RELEASE_ROOT:-${IMAGEWAM_ROOT}/checkpoints/imagewam_release/robotwin/flux2_klein_4b}"
CHECKPOINT="${CHECKPOINT:-${RELEASE_ROOT}/model.pt}"
DATASET_STATS="${DATASET_STATS:-${RELEASE_ROOT}/dataset_stats.json}"
RELEASE_CONFIG="${RELEASE_CONFIG:-${RELEASE_ROOT}/config.yaml}"
FLUX2_MODEL_PATH="${FLUX2_MODEL_PATH:-${IMAGEWAM_ROOT}/checkpoints/flux2/FLUX.2-klein-base-4B/flux-2-klein-base-4b.safetensors}"
AE_MODEL_PATH="${AE_MODEL_PATH:-${IMAGEWAM_ROOT}/checkpoints/flux2/FLUX.2-dev/ae.safetensors}"
FLUX2_SRC_PATH="${FLUX2_SRC_PATH:-${IMAGEWAM_ROOT}/third_party/flux2}"
QWEN3_MODEL_PATH="${QWEN3_MODEL_PATH:-${IMAGEWAM_ROOT}/checkpoints/qwen/Qwen3-4B}"

SIM_CFG_NAME="${SIM_CFG_NAME:-sim_robotwin.yaml}"
SIM_TASK="${SIM_TASK:-robotwin_flux2_klein_4b_base_clean_imagewam}"
DEVICE="${DEVICE:-cuda:0}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
INFERENCE_SEED="${INFERENCE_SEED:-42}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-20}"

CANONICAL_CHECKPOINT_SHA256="f405b144f14bfb7a82ad6e4fea70d266b5526c9bb4e1e985a6e03f0c18da50f1"
CANONICAL_DATASET_STATS_SHA256="7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"

case "${CACHE_SCOPE}" in
  one_row|full) ;;
  *)
    echo "CACHE_SCOPE must be one_row or full, got ${CACHE_SCOPE}" >&2
    exit 2
    ;;
esac
if [[ "${PAIR_MANIFEST_NAME}" == */* || ! "${PAIR_MANIFEST_NAME}" =~ ^[A-Za-z0-9._-]+\.json$ ]]; then
  echo "PAIR_MANIFEST_NAME must be one safe JSON basename" >&2
  exit 2
fi
if [[ "${OUTPUT_DIR}" != /* ]]; then
  echo "OUTPUT_DIR must be absolute: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
  echo "Refusing to mix with an existing smoke output: ${OUTPUT_DIR}" >&2
  exit 2
fi
if [[ ! -d "${PAIR_ROOT}" ]]; then
  echo "PAIR_ROOT is not a directory: ${PAIR_ROOT}" >&2
  exit 2
fi
if ! find "${PAIR_ROOT}" -type f -name "${PAIR_MANIFEST_NAME}" -print -quit | grep -q .; then
  echo "No explicitly selected ${PAIR_MANIFEST_NAME} below ${PAIR_ROOT}" >&2
  exit 2
fi
for required_file in \
  "${CHECKPOINT}" \
  "${DATASET_STATS}" \
  "${RELEASE_CONFIG}" \
  "${FLUX2_MODEL_PATH}" \
  "${AE_MODEL_PATH}"; do
  if [[ ! -s "${required_file}" ]]; then
    echo "Required model asset is missing or empty: ${required_file}" >&2
    exit 2
  fi
done
for required_dir in "${FLUX2_SRC_PATH}" "${QWEN3_MODEL_PATH}"; do
  if [[ ! -d "${required_dir}" ]]; then
    echo "Required model directory is missing: ${required_dir}" >&2
    exit 2
  fi
done

PAIR_ROOT_RESOLVED="$(readlink -f -- "${PAIR_ROOT}")"
OUTPUT_PARENT_RESOLVED="$(readlink -m -- "$(dirname -- "${OUTPUT_DIR}")")"
case "${OUTPUT_PARENT_RESOLVED}/" in
  "${PAIR_ROOT_RESOLVED}/"*)
    echo "OUTPUT_DIR must not be inside the immutable pair source: ${PAIR_ROOT}" >&2
    exit 2
    ;;
esac

mkdir -p "${OUTPUT_DIR}"
STATUS_FILE="${OUTPUT_DIR}/pipeline_status.txt"
CURRENT_STAGE="bootstrap"
PIPELINE_COMPLETE=false
on_exit() {
  local exit_code=$?
  if [[ "${PIPELINE_COMPLETE}" != true ]]; then
    printf '%s\n' \
      "state=failed" \
      "scientific=false" \
      "cache_scope=${CACHE_SCOPE}" \
      "failed_stage=${CURRENT_STAGE}" \
      "exit_code=${exit_code}" \
      "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
      > "${STATUS_FILE}"
  fi
}
trap on_exit EXIT

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"

INSTRUCTION_MANIFEST="${OUTPUT_DIR}/matched_instructions.json"
PREFLIGHT_REPORT="${OUTPUT_DIR}/frozen_cache_preflight.report.json"
FROZEN_CACHE="${OUTPUT_DIR}/frozen_imagewam_cache.npz"
CACHE_REPORT="${OUTPUT_DIR}/frozen_imagewam_cache.report.json"
ORACLE_ARCHIVE="${OUTPUT_DIR}/geobind_oracle_development_v3.npz"
EXPORT_REPORT="${OUTPUT_DIR}/geobind_oracle_development_v3.report.json"
GATE_REPORT="${OUTPUT_DIR}/geobind_oracle_contract_only.json"

check_json() {
  local json_path="$1"
  shift
  "${CONTROL_PYTHON_BIN}" - "${json_path}" "$@" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
payload = json.loads(path.read_text(encoding="utf-8"))
for assertion in sys.argv[2:]:
    key, expected_json = assertion.split("=", 1)
    value = payload
    for component in key.split("."):
        value = value[component]
    expected = json.loads(expected_json)
    if value != expected:
        raise SystemExit(
            f"{path}: {key}={value!r}, expected {expected!r}"
        )
PY
}

check_npz_scalar() {
  local npz_path="$1"
  local key="$2"
  local expected_json="$3"
  "${CONTROL_PYTHON_BIN}" - "${npz_path}" "${key}" "${expected_json}" <<'PY'
import json
from pathlib import Path
import sys

import numpy as np

path = Path(sys.argv[1])
key = sys.argv[2]
expected = json.loads(sys.argv[3])
with np.load(path, allow_pickle=False) as archive:
    if key not in archive.files:
        raise SystemExit(f"{path}: missing NPZ field {key!r}")
    value = np.asarray(archive[key])
    if value.ndim != 0:
        raise SystemExit(f"{path}: {key} must be scalar, got {value.shape}")
    actual = value.item()
if actual != expected:
    raise SystemExit(f"{path}: {key}={actual!r}, expected {expected!r}")
PY
}

COMMON_PRODUCER_ARGS=(
  --pair-root "${PAIR_ROOT}"
  --pair-manifest-name "${PAIR_MANIFEST_NAME}"
  --checkpoint "${CHECKPOINT}"
  --dataset-stats "${DATASET_STATS}"
  --release-config "${RELEASE_CONFIG}"
  --flux2-model-path "${FLUX2_MODEL_PATH}"
  --ae-model-path "${AE_MODEL_PATH}"
  --flux2-src-path "${FLUX2_SRC_PATH}"
  --qwen3-model-path "${QWEN3_MODEL_PATH}"
  --instruction-manifest "${INSTRUCTION_MANIFEST}"
  --sim-cfg-name "${SIM_CFG_NAME}"
  --sim-task "${SIM_TASK}"
  --device "${DEVICE}"
  --mixed-precision "${MIXED_PRECISION}"
  --action-horizon 16
  --num-inference-steps "${NUM_INFERENCE_STEPS}"
  --seed "${INFERENCE_SEED}"
  --rand-device cpu
  --robotwin-camera-layout compact_288x256
  --expected-checkpoint-sha256 "${CANONICAL_CHECKPOINT_SHA256}"
  --expected-dataset-stats-sha256 "${CANONICAL_DATASET_STATS_SHA256}"
  --allow-development-legacy-pairs
)

CURRENT_STAGE="instruction_manifest"
echo "[geobind-dev-smoke] stage=${CURRENT_STAGE}"
"${PYTHON_BIN}" scripts/data/write_geobind_matched_instruction_manifest.py \
  --pair-root "${PAIR_ROOT}" \
  --pair-manifest-name "${PAIR_MANIFEST_NAME}" \
  --allow-development-legacy-pairs \
  --output "${INSTRUCTION_MANIFEST}" \
  2>&1 | tee "${OUTPUT_DIR}/instruction_manifest.log"
check_json "${INSTRUCTION_MANIFEST}" \
  'provenance="robotwin_matched_arm_neutral_instruction_v1"' \
  "pair_manifest_name=\"${PAIR_MANIFEST_NAME}\"" \
  'scientific_canonical=false'

CURRENT_STAGE="producer_preflight"
echo "[geobind-dev-smoke] stage=${CURRENT_STAGE}"
"${PYTHON_BIN}" scripts/data/produce_geobind_frozen_cache.py \
  "${COMMON_PRODUCER_ARGS[@]}" \
  --report "${PREFLIGHT_REPORT}" \
  --preflight-only \
  2>&1 | tee "${OUTPUT_DIR}/producer_preflight.log"
check_json "${PREFLIGHT_REPORT}" \
  'status="PASS"' \
  'mode="preflight"' \
  "pair_manifest_name=\"${PAIR_MANIFEST_NAME}\"" \
  'scientific_canonical=false' \
  'allow_development_legacy_pairs=true' \
  'model_loaded=false'

CURRENT_STAGE="frozen_cache"
echo "[geobind-dev-smoke] stage=${CURRENT_STAGE} scope=${CACHE_SCOPE}"
CACHE_SCOPE_ARGS=()
if [[ "${CACHE_SCOPE}" == one_row ]]; then
  CACHE_SCOPE_ARGS=(--development-max-rows 1)
fi
"${PYTHON_BIN}" scripts/data/produce_geobind_frozen_cache.py \
  "${COMMON_PRODUCER_ARGS[@]}" \
  --output "${FROZEN_CACHE}" \
  --report "${CACHE_REPORT}" \
  "${CACHE_SCOPE_ARGS[@]}" \
  2>&1 | tee "${OUTPUT_DIR}/producer.log"

if [[ "${CACHE_SCOPE}" == one_row ]]; then
  check_json "${CACHE_REPORT}" \
    'status="PASS"' \
    'mode="produce"' \
    'cache_row_count=1' \
    'development=true' \
    'exporter_compatible=false' \
    'cache_provenance="frozen_imagewam_aligned_cache_development_v2"' \
    'scientific_canonical=false'
  check_npz_scalar "${FROZEN_CACHE}" schema_version '2'
  check_npz_scalar "${FROZEN_CACHE}" provenance \
    '"frozen_imagewam_aligned_cache_development_v2"'
  check_npz_scalar "${FROZEN_CACHE}" scientific_canonical 'false'
  printf '%s\n' \
    "state=completed" \
    "scientific=false" \
    "cache_scope=one_row" \
    "instruction_manifest=PASS" \
    "producer_preflight=PASS" \
    "frozen_cache=PASS" \
    "archive=SKIPPED_ONE_ROW_CACHE_CANNOT_COVER_COMPLETE_PAIR_MANIFEST" \
    "gate=SKIPPED_NO_ARCHIVE" \
    "decision=DEVELOPMENT_REAL_MODEL_SMOKE_ONLY" \
    "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "${STATUS_FILE}"
  PIPELINE_COMPLETE=true
  echo "[geobind-dev-smoke] completed scientific=false archive=skipped gate=skipped"
  exit 0
fi

check_json "${CACHE_REPORT}" \
  'status="PASS"' \
  'mode="produce"' \
  'development=true' \
  'exporter_compatible=false' \
  'cache_provenance="frozen_imagewam_aligned_cache_development_v2"' \
  'scientific_canonical=false'
check_npz_scalar "${FROZEN_CACHE}" schema_version '2'
check_npz_scalar "${FROZEN_CACHE}" provenance \
  '"frozen_imagewam_aligned_cache_development_v2"'
check_npz_scalar "${FROZEN_CACHE}" scientific_canonical 'false'

CURRENT_STAGE="development_archive"
echo "[geobind-dev-smoke] stage=${CURRENT_STAGE} scientific=false"
"${PYTHON_BIN}" scripts/data/export_geobind_oracle_archive.py \
  --pair-root "${PAIR_ROOT}" \
  --pair-manifest-name "${PAIR_MANIFEST_NAME}" \
  --frozen-cache "${FROZEN_CACHE}" \
  --output "${ORACLE_ARCHIVE}" \
  --report "${EXPORT_REPORT}" \
  --allow-development-legacy \
  2>&1 | tee "${OUTPUT_DIR}/export.log"
check_json "${EXPORT_REPORT}" \
  'status="PASS"' \
  'scientific=false' \
  "pair_manifest_name=\"${PAIR_MANIFEST_NAME}\""
check_npz_scalar "${ORACLE_ARCHIVE}" schema_version '3'
check_npz_scalar "${ORACLE_ARCHIVE}" provenance \
  '"robotwin_expert_replanned_development_v3"'
check_npz_scalar "${ORACLE_ARCHIVE}" scientific_canonical 'false'

CURRENT_STAGE="non_scientific_contract_gate"
echo "[geobind-dev-smoke] stage=${CURRENT_STAGE} scientific=false"
"${PYTHON_BIN}" scripts/analysis/run_geobind_oracle_gate.py \
  --archive "${ORACLE_ARCHIVE}" \
  --output "${GATE_REPORT}" \
  --contract-only \
  --allow-noncanonical-provenance \
  2>&1 | tee "${OUTPUT_DIR}/gate.log"
check_json "${GATE_REPORT}" \
  'contract.status="PASS"' \
  'decision="CONTRACT_ONLY"'

printf '%s\n' \
  "state=completed" \
  "scientific=false" \
  "cache_scope=full" \
  "instruction_manifest=PASS" \
  "producer_preflight=PASS" \
  "frozen_cache=PASS" \
  "archive=PASS_DEVELOPMENT_ONLY" \
  "gate=PASS_NON_SCIENTIFIC_CONTRACT_ONLY" \
  "decision=DEVELOPMENT_CONTRACT_ONLY" \
  "updated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  > "${STATUS_FILE}"
PIPELINE_COMPLETE=true
echo "[geobind-dev-smoke] completed scientific=false archive=development gate=contract-only"
