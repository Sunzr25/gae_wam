#!/usr/bin/env bash
set -euo pipefail
umask 022
cd /data/user/mask3dimagewam/maskimagewam
phase="${1:-pilot}"
[[ "$phase" == pilot || "$phase" == remaining ]] || exit 2
root="$PWD"
out="$root/artifacts/mechanism_effect_validation/20260916_r1"
py=/data/user/mask3dimagewam/.target3d_venv/bin/python
sam=/data/user/mask3dimagewam/envs/sam3/bin/python
flux=/data/user/gae_wam/ImageWAM/third_party/flux2
vendor="$root/artifacts/launch_bundles/libero_mask_imagewam_eval_20260915_r1/code/vendor"
export PYTHONPATH="$vendor:$root:$root/src:$root/experiments/libero:$root/third_party/LIBERO-plus:$flux/src:$flux"
export LIBERO_CONFIG_PATH="$root/configs/eval/libero_plus_runtime" LIBERO_BENCHMARK_PROVIDER=libero
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/cache/numba" MPLCONFIGDIR="$out/cache/matplotlib"
script=scripts/analysis/run_mechanism_effect_validation_20260916.py

nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader > "$out/logs/${phase}_allocation.txt"
test "$(wc -l < "$out/logs/${phase}_allocation.txt")" -eq 8
pids=()
wait_stage() {
  local failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  pids=()
  [[ "$failed" == 0 ]]
}
for shard in 0 1; do
  CUDA_VISIBLE_DEVICES='' "$py" "$script" replay --output "$out" --phase "$phase" --shard "$shard" --shards 2 > "$out/logs/${phase}_replay_${shard}.log" 2>&1 &
  pids+=("$!")
done
wait_stage
methods=(imagewam effectwam grounding_only 2d_only)
shards=1
[[ "$phase" == pilot ]] || shards=2
for i in 0 1 2 3; do
  for ((shard=0; shard<shards; shard++)); do
    gpu=$((i * shards + shard))
    CUDA_VISIBLE_DEVICES="$gpu" "$py" "$script" future --output "$out" --phase "$phase" --method "${methods[$i]}" --shard "$shard" --shards "$shards" > "$out/logs/${phase}_future_${methods[$i]}_${shard}.log" 2>&1 &
    pids+=("$!")
  done
done
wait_stage
for shard in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$shard" "$sam" "$script" segment --output "$out" --phase "$phase" --shard "$shard" --shards 8 > "$out/logs/${phase}_segment_${shard}.log" 2>&1 &
  pids+=("$!")
done
wait_stage
CUDA_VISIBLE_DEVICES='' "$py" "$script" validate --output "$out" --phase "$phase"
if [[ "$phase" == remaining ]]; then
  CUDA_VISIBLE_DEVICES='' "$py" scripts/analysis/summarize_mechanism_effect_validation_20260916.py --output "$out" --phase all
fi
echo "Completed $phase. No automatic expansion, no training, no benchmark job."
