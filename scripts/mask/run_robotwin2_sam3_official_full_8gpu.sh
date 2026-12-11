#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
cd "${REPO_ROOT}"

NUM_GPUS="${NUM_GPUS:-8}"
ACTION="${ROBOTWIN_MASK_LABEL_ACTION:-pilot_then_full}"
DATA_ROOT="${ROBOTWIN_DATA_ROOT:-/data/user/gae_wam/ImageWAM/data/robotwin2.0}"
DATASET_ROOT="${ROBOTWIN_ROOT:-${DATA_ROOT}/robotwin_unified}"
PREP_ROOT="${ROBOTWIN_PREP_ROOT:-${DATA_ROOT}/imagewam_prepared}"
PILOT_ROOT="${ROBOTWIN_RANDOMIZED_MASK_PILOT_ROOT:-${PREP_ROOT}/robotwin_sam3_masks_randomized_pilot50_v1}"
FULL_ROOT="${ROBOTWIN_OFFICIAL_MASK_ROOT:-${PREP_ROOT}/robotwin_sam3_masks_official_27500_v1}"
ARTIFACT_ROOT="${REPO_ROOT}/artifacts/robotwin_geoeffect/official_27500_mask_labels_v1"
SAM_PYTHON="${SAM_PYTHON:-${REPO_ROOT}/../envs/sam3/bin/python}"
SAM3_REPO="${SAM3_REPO:-${REPO_ROOT}/../third_party/sam3}"
SAM_CHECKPOINT="${SAM_CHECKPOINT:-${REPO_ROOT}/../checkpoints/sam3_modelscope/sam3.pt}"
SAM_VERSION="${SAM_VERSION:-sam3}"
PILOT_MIN_TWO_VIEW_FRAME_FRACTION="${PILOT_MIN_TWO_VIEW_FRAME_FRACTION:-0.10}"

fail() {
  echo "[robotwin-official-mask:error] $*" >&2
  exit 2
}

case "${ACTION}" in
  pilot|pilot_then_full|full) ;;
  *) fail "ROBOTWIN_MASK_LABEL_ACTION must be pilot, pilot_then_full, or full" ;;
esac
[[ "${NUM_GPUS}" -eq 8 ]] || fail "official annotation uses exactly eight GPU shards"
for path in \
  "${DATASET_ROOT}/meta/info.json" \
  "${SAM_PYTHON}" \
  "${SAM3_REPO}" \
  "${SAM_CHECKPOINT}"; do
  [[ -e "${path}" ]] || fail "missing required input: ${path}"
done

mkdir -p "${ARTIFACT_ROOT}/logs"
exec {LOCK_FD}>"${ARTIFACT_ROOT}/.annotation.lock"
flock -n "${LOCK_FD}" || fail "another official RoboTwin mask annotation is active"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_IDS <<<"${CUDA_VISIBLE_DEVICES}"
else
  mapfile -t GPU_IDS < <(nvidia-smi -L | awk -F: '{print NR-1}')
fi
[[ "${#GPU_IDS[@]}" -eq "${NUM_GPUS}" ]] \
  || fail "expected ${NUM_GPUS} visible GPUs, found ${#GPU_IDS[@]}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

timestamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

progress_line() {
  local root="$1"
  "${SAM_PYTHON}" - "${root}" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
manifest_path = root / "manifest.json"
if not manifest_path.is_file():
    print("store=initializing")
    raise SystemExit(0)
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
processed = np.load(root / manifest["files"]["processed"], mmap_mode="r")
done = int(processed.sum())
total = int(processed.size)
print(f"episode_cameras={done}/{total} fraction={done/max(total,1):.6f}")
PY
}

run_shards() {
  local variant="$1"
  local output_root="$2"
  local stage="$3"
  shift 3
  local extra_args=("$@")
  local common=(
    --dataset-root "${DATASET_ROOT}"
    --output-dir "${output_root}"
    --variant "${variant}"
    --sam3-repo "${SAM3_REPO}"
    --sam-version "${SAM_VERSION}"
    --checkpoint "${SAM_CHECKPOINT}"
    --observation-offsets 0 16
    "${extra_args[@]}"
  )

  echo "[$(timestamp)] [robotwin-official-mask] initialize stage=${stage} root=${output_root}"
  "${SAM_PYTHON}" scripts/mask/generate_robotwin2_sam3_masks_v3_video.py \
    "${common[@]}" --initialize-only \
    >"${ARTIFACT_ROOT}/logs/${stage}_initialize.log" 2>&1

  mkdir -p "${output_root}/logs"
  local pids=()
  for ((shard=0; shard<NUM_GPUS; shard++)); do
    local gpu="${GPU_IDS[shard]}"
    local log="${ARTIFACT_ROOT}/logs/${stage}_shard-$(printf '%03d' "${shard}").log"
    echo "[$(timestamp)] [robotwin-official-mask] stage=${stage} shard=${shard} gpu=${gpu} log=${log}"
    CUDA_VISIBLE_DEVICES="${gpu}" \
      "${SAM_PYTHON}" scripts/mask/generate_robotwin2_sam3_masks_v3_video.py \
        "${common[@]}" --num-shards "${NUM_GPUS}" --shard-index "${shard}" \
        >"${log}" 2>&1 &
    pids+=("$!")
  done

  while :; do
    local running=0
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then running=$((running + 1)); fi
    done
    echo "[$(timestamp)] [robotwin-official-mask:heartbeat] stage=${stage} running=${running} $(progress_line "${output_root}")"
    (( running > 0 )) || break
    sleep 60
  done

  local status=0
  for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then status=1; fi
  done
  if (( status != 0 )); then
    for log in "${ARTIFACT_ROOT}/logs/${stage}_shard-"*.log; do
      echo "===== ${log} =====" >&2
      tail -n 80 "${log}" >&2 || true
    done
    fail "one or more ${stage} annotation shards failed; rerunning this script resumes completed episode-cameras"
  fi
}

run_pilot_and_audit() {
  if [[ ! -s "${PILOT_ROOT}/manifest.json" ]] \
    || ! grep -q '"status": "complete"' "${PILOT_ROOT}/manifest.json"; then
    run_shards randomized "${PILOT_ROOT}" randomized_pilot --one-episode-per-task
  fi
  "${SAM_PYTHON}" scripts/mask/audit_robotwin2_mask_store.py \
    --mask-store "${PILOT_ROOT}" --require-complete \
    --min-two-view-frame-fraction "${PILOT_MIN_TWO_VIEW_FRAME_FRACTION}" \
    --output-json "${ARTIFACT_ROOT}/randomized_pilot_store_audit.json" \
    >"${ARTIFACT_ROOT}/logs/randomized_pilot_store_audit.log"
  "${SAM_PYTHON}" scripts/analysis/audit_robotwin_full50_mask_pilot.py \
    --mask-root "${PILOT_ROOT}" --variant randomized \
    --output "${ARTIFACT_ROOT}/randomized_pilot_task_audit.json" \
    >"${ARTIFACT_ROOT}/logs/randomized_pilot_task_audit.log"
  echo "[$(timestamp)] [robotwin-official-mask:pilot] PASS report=${ARTIFACT_ROOT}/randomized_pilot_task_audit.json"
}

AVAILABLE_KIB="$(df -Pk "${PREP_ROOT}" | awk 'NR==2 {print $4}')"
[[ "${AVAILABLE_KIB}" =~ ^[0-9]+$ ]] || fail "cannot determine shared-disk space"
(( AVAILABLE_KIB >= 80 * 1024 * 1024 )) \
  || fail "full packed mask store requires at least 80 GiB free; found $((AVAILABLE_KIB / 1024 / 1024)) GiB"

if [[ "${ACTION}" == "pilot" || "${ACTION}" == "pilot_then_full" ]]; then
  run_pilot_and_audit
fi
if [[ "${ACTION}" == "pilot" ]]; then
  exit 0
fi
if [[ "${ACTION}" == "full" && ! -s "${ARTIFACT_ROOT}/randomized_pilot_task_audit.json" ]]; then
  fail "full annotation requires the randomized pilot audit; run the default pilot_then_full action"
fi

run_shards full "${FULL_ROOT}" official_27500
"${SAM_PYTHON}" scripts/mask/audit_robotwin2_mask_store.py \
  --mask-store "${FULL_ROOT}" --require-complete \
  --output-json "${ARTIFACT_ROOT}/official_27500_store_audit.json" \
  >"${ARTIFACT_ROOT}/logs/official_27500_store_audit.log"
echo "[$(timestamp)] [robotwin-official-mask:done] root=${FULL_ROOT} audit=${ARTIFACT_ROOT}/official_27500_store_audit.json"
