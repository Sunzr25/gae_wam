#!/usr/bin/env bash
set -euo pipefail
cd /data/user/mask3dimagewam/maskimagewam
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
BASE=/data/user/mask3dimagewam
REPORT=artifacts/reports/astribot_mask_budget_v4_20260907
ATTEMPT="${PROBE_ATTEMPT:-r2}"
mkdir -p "$REPORT/probe_logs_$ATTEMPT"
pids=()
for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$gpu" "$BASE/envs/sam3/bin/python" \
    scripts/analysis/probe_astribot_mask_budget_v4.py \
    --cases "$REPORT/probe_cases.json" --case-index "$gpu" \
    --output-dir "$REPORT/probes_$ATTEMPT" --sam3-repo "$BASE/third_party/sam3" \
    --checkpoint "$BASE/checkpoints/sam3_modelscope/sam3.pt" \
    > "$REPORT/probe_logs_$ATTEMPT/case-$gpu.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
