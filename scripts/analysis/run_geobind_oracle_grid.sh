#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ARCHIVE="${1:?usage: run_geobind_oracle_grid.sh ARCHIVE [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-${REPO_ROOT}/artifacts/geobind/oracle_grid}"
PYTHON_BIN="${PYTHON_BIN:-${REPO_ROOT}/../.target3d_venv/bin/python}"
DEVICE="${DEVICE:-cuda:0}"
STEPS="${STEPS:-1000}"
PAIR_WEIGHT="${PAIR_WEIGHT:-1.0}"

TASKS=(beat_block_hammer handover_block scan_object put_object_cabinet)
OPTIMIZATION_SEEDS=(13 29 47)

mkdir -p "${OUTPUT_DIR}"
cd "${REPO_ROOT}"

for task_index in "${!TASKS[@]}"; do
  test_task="${TASKS[${task_index}]}"
  validation_index="$(((task_index + 1) % ${#TASKS[@]}))"
  validation_task="${TASKS[${validation_index}]}"
  for optimization_seed in "${OPTIMIZATION_SEEDS[@]}"; do
    output="${OUTPUT_DIR}/${test_task}__optseed${optimization_seed}.json"
    PYTHONPATH=src:. "${PYTHON_BIN}" \
      scripts/analysis/run_geobind_oracle_gate.py \
      --archive "${ARCHIVE}" \
      --output "${output}" \
      --test-task "${test_task}" \
      --validation-task "${validation_task}" \
      --seed "${optimization_seed}" \
      --pair-weight "${PAIR_WEIGHT}" \
      --steps "${STEPS}" \
      --device "${DEVICE}"
  done
done

PYTHONPATH=src:. "${PYTHON_BIN}" \
  scripts/analysis/aggregate_geobind_oracle_grid.py \
  --input-dir "${OUTPUT_DIR}" \
  --output "${OUTPUT_DIR}/grid_summary.json"
