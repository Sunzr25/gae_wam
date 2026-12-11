# Target-token replan latency benchmark

`scripts/benchmark/benchmark_target3d_replan_latency.py` measures complete
FLUX.2 action-replan calls for three modes:

- `baseline`: target module disabled;
- `target_2d`: target module enabled with 2D target tokens;
- `target_3d`: target module enabled with calibrated multi-view 3D target
  tokens.

All modes use the same model instance, checkpoint, real processed observation,
cached language context, proprioception, action horizon, denoising steps, seed,
and random-noise device. Standard inference passes no mask and no depth. Camera
intrinsics/extrinsics are supplied only as the lightweight geometry needed by
the target-token module. The timed region is the complete
`infer_action_flux2` call, bracketed by CUDA synchronization.

The official A800 protocol is 20 warmup replans followed by 100 measured
replans per mode:

```bash
PYTHONPATH=src /data/user/mask3dimagewam/.target3d_venv/bin/python \
  scripts/benchmark/benchmark_target3d_replan_latency.py \
  --config /path/to/run/config.yaml \
  --checkpoint /path/to/checkpoints/weights/step_000100.pt \
  --output artifacts/benchmarks/target3d_replan_latency_a800_w20_m100.json \
  --warmup 20 \
  --measure 100 \
  --num-inference-steps 10
```

The JSON report includes raw latency samples, P50/P95/mean/min/max, absolute
and incremental peak CUDA allocated/reserved memory, sample shapes, checkpoint
paths, GPU/software metadata, and explicit no-mask/no-depth protocol flags.

The strict efficient endpoint can be reproduced with:

```bash
--target-layer-stride 100 \
--target-view-feature-size 8 8 \
--share-target-visual-projection \
--target-refine-layers 0 \
--disable-future-target-tokens \
--disable-pad-missing-future
```

There are 25 global FLUX.2 layers, so stride 100 activates target K/V only at
layer 0. Refinement and future prediction are skipped at runtime while their
parameters remain in the model; old full checkpoints therefore still load
strictly. The corresponding task is
`libero_flux2_klein_4b_target3d_efficient_imagewam`. The main target3D task
retains the full 14×14, two-refinement-layer, future-token, stride-1 path.

## A800 result (20 warmup / 100 measured)

The run in
`artifacts/benchmarks/target3d_replan_latency_a800_w20_m100.json` used a real
two-view 224×448 RGB mosaic, normalized proprioception, cached language
context, a 16-step action chunk, and 10 action-denoising steps.

| Mode | P50 (ms) | P95 (ms) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: |
| baseline | 271.55 | 281.42 | 9.837 |
| target_2d | 371.37 | 394.39 | 9.837 |
| target_3d | 371.32 | 397.01 | 9.837 |

The target-3D path adds 99.77 ms (36.74%) to baseline P50, but only -0.05 ms
relative to target-2D P50. In this implementation, therefore, the cost is the
shared target-token conditioning path; calibrated 3D lifting/refinement has no
measurable median overhead beyond target-2D. The target-3D mean (381.99 ms) is
higher than its median because the unfiltered run retained a few system
latency spikes; P50 and P95 are the intended robust summaries. The all-layer
variant does not meet the month plan's total-overhead target of 5%; the
efficient results are reported separately below without relabeling the
all-layer result.

## Efficient and profiling results

All formal rows use the same A800, real sample, checkpoint, action horizon,
10 denoising steps, 20 warmups, and 100 measurements.

| Variant | P50 baseline | P50 target3D | Delta |
| --- | ---: | ---: | ---: |
| full module, KV stride 8 | 278.97 ms | 318.84 ms | +39.87 ms / +14.29% |
| strict efficient, one KV layer | 269.40 ms | 295.61 ms | +26.21 ms / +9.73% |

The strict report is
`artifacts/benchmarks/target3d_replan_latency_a800_efficient_strict_w20_m100.json`.
It passes finite-action and checkpoint-compatibility checks but does not pass
the original 5% latency target.

Two shorter 10-warmup/50-measurement profiling runs disabled target K/V while
still building 3D tokens. The 8×8 path added about 22.86 ms P50; a 4×4 path
with temporal reference reuse added about 19.29 ms. These are diagnostic,
not formal policy variants. They establish that eager target construction
(feature split/projection, projection geometry, sampling, and many small CUDA
kernels) dominates the remaining cost. A fused target-attention kernel alone
cannot close the 5% gap; a compiled/fused target module or asynchronous
temporal update is the appropriate next deployment optimization.

The benchmark-only `--disable-target-kv` switch exists solely for this cost
decomposition and must not be used for policy evaluation because it prevents
3D tokens from affecting actions.

## Temporal re-triangulation/fusion microbenchmark (2026-07-31)

The full 14×14 target module was also measured directly on one idle A800 with
two views, eight target tokens, two deformable refinement layers, bf16 visual
features, 80 warmups, and 400 measurements:

| Reference mode | Mean (ms) | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| legacy previous-state reuse | 5.306 | 5.274 | 5.408 |
| current-view re-triangulation | 6.716 | 6.692 | 6.802 |
| re-triangulation + confidence fusion | 7.823 | 7.657 | 8.657 |

Confidence fusion adds 2.383 ms P50 relative to legacy reuse. Against the
371.32 ms full target3D replan above this is about 0.64%, and it runs once per
replan rather than once per environment step. With five queued actions per
replan, its amortized cost is below 0.5 ms per environment step.
