# Target-centric 3D ImageWAM implementation status

Status date: 2026-07-28.

## Current outcome

The target-centric 3D path is implemented. LIBERO masks, calibrated geometry,
and the complete every-fourth-frame pseudo-depth package are ready. Both the
100-step no-pseudo and 100-step full-pseudo warmups have passed, including
nonzero geometry, cross-view, pseudo-depth, and KV-adapter gradients.
Formal A800 latency measurements are complete for the dense and several
efficient paths. The original 5% target has not yet been met; profiling shows
that eager target-token construction, rather than online depth or dense 3D
reconstruction, is now the dominant deployment cost.

| Area | Status | Evidence / remaining gate |
| --- | --- | --- |
| Target 2D/3D module and gated KV adapter | Implemented | Unit and integration tests; checkpoint contains both modules |
| LIBERO target masks | Ready | 277,713 frames, 2 cameras, packed target-only mask store |
| LIBERO K/T geometry | Ready | `target_geometry_v1`, 277,713 frames, 2 cameras, offsets `[0,16]` |
| No-pseudo training | Passed warmup | 100 steps completed, seed 42 |
| Checkpoint updates | Passed | All target tensors finite; geometry 50/56 and adapter 9/10 tensors differ between audited checkpoints; 25/25 step-100 gates nonzero |
| Offline pseudo-depth code | Smoke passed | Inverse-depth orientation corrected; real CPU inference on frames `[0,4]` |
| Full LIBERO pseudo-depth | Ready | 8/8 shards merged; 69,429 valid stride-4 frames; packaged immutably with K/T |
| Formal all-layer latency measurement | Complete; acceptance **not met** | Baseline `271.55/281.42`, 2D `371.37/394.39`, 3D `371.32/397.01` ms P50/P95; target3D P50 is 36.74% above baseline |
| Efficient deployment ablation | Implemented and measured | State-dict-compatible runtime skips, 8×8 grid, shared projection, one active KV layer; P50 overhead 26.21 ms / 9.73% |
| Full LIBERO training/evaluation | **Ready to submit, not complete** | J1 asset/preflight gates pass; an external 8-GPU queue allocation is still required |
| RoboTwin target3d | **Blocked** | Three-view RGB exists, but offline K/T, masks, Qwen cache, action init, and non-idle filter are missing |

## LIBERO geometry

The completed sidecar is:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/
  libero_target_geometry_v1
```

It contains per-frame OpenCV intrinsics, world-to-camera transforms, explicit
view validity, and episode boundaries for all 277,713 frames. Calibration was
derived from MuJoCo truth plus per-frame end-effector pose; it does not use
identity or RGB-estimated K/T. The external camera is calibrated per task/arena,
and the wrist transform is dynamically composed.

The original geometry-only sidecar remains unchanged. Training with the weak
prior uses the immutable hardlink package:

```text
/data/user/gae_wam/ImageWAM/data/libero_mujoco3.3.2/
  libero_target_geometry_v1_pseudo
```

## Training and checkpoint evidence

The completed 100-step no-pseudo run is:

```text
/data/user/gae_wam/ImageWAM/runs/target3d/libero/
  warmup100-libero-target3d-no-pseudo-20260728
```

Its weight checkpoint stores step 100 and its trainer state reports
`global_step=100`. The run proves that the current data, geometry, target
module, KV adapter, loss path, optimizer, save path, and evaluation hook can
execute together for 100 steps. It is not a final policy result.

The read-only checkpoint audit is available at:

- `artifacts/checkpoint_audits/target3d_step2_vs_step100_20260728.json`
- `artifacts/checkpoint_audits/target3d_step2_vs_step100_20260728.md`

Both 8.5 GiB checkpoints load successfully and all tensors in MoT, proprio,
target geometry, and target KV adapter are finite. At step 100 all 25 gates
are nonzero with raw range `[-4.5967e-4, 1.3046e-3]`. The four zero-initialized
per-layer K/V scale/bias tensors are also nonzero throughout.

The two checkpoints come from different run directories rather than a literal
resume chain, so large random-projection deltas should not be interpreted as a
clean 98-step trajectory. The zero-initialized fields leaving zero are the
stronger evidence that training updates reach the new branch.

The complete packaged pseudo-depth path was then exercised in:

```text
/data/user/gae_wam/ImageWAM/runs/target3d/libero/
  smoke-libero-target3d-full-pseudo-fallback-20260728
```

The two-step run loaded real RGB, target masks, K/T, and packaged pseudo-depth,
completed train/eval/save, and produced nonzero cross-view and pseudo-depth
losses. On a deterministic valid sample, the weighted cross-view and
pseudo-depth losses were approximately `0.00220` and `0.00530`; gradients
reached 54 target-geometry tensors and 10 adapter tensors. This check also
exposed and fixed an initial all-invisible triangulation dead branch by using
small calibrated workspace anchors only when random initial rays lack common
view support.

A subsequent 100-step full-pseudo run exposed a delayed NaN at about step 81.
The cause was the weak-depth normalization expression
`sqrt(variance).clamp_min(eps)`: constant-depth workspace anchors have zero
variance, so the forward value was finite but the derivative of `sqrt(0)` was
infinite. The implementation now clamps variance before taking the square
root and has a constant-depth finite-backward regression test.

The fixed run completed train, validation, weights, and optimizer-state save:

```text
/data/user/gae_wam/ImageWAM/runs/target3d/libero/
  warmup100-libero-target3d-full-pseudo-fixed-20260728
```

At step 100, `val_loss=1.4859`, `action_l2=0.1541`, and `action_l1=0.2676`.
All 56 target-geometry tensors and all 10 target-KV tensors in the saved
checkpoint are finite; all 25 gates are nonzero with raw range approximately
`[-1.152e-3, 1.472e-3]`. The machine-readable audit is
`artifacts/checkpoint_audits/target3d_full_pseudo_step100_20260728.json`.

## Pseudo-depth

The local official Transformers checkpoint is:

```text
/data/user/gae_wam/ImageWAM/checkpoints/depth_anything/
  Depth-Anything-V2-Small-hf
```

The 2026-07-28 dry-run validated the full 277,713×2 RGB schedule. Depth
Anything V2's relative output was then confirmed to have inverse-depth
orientation. The generator now stores its negative so supervision follows the
expected near-to-far ordering.

The post-fix CPU smoke generated `float16 [2,2,112,112]` for frames `[0,4]`;
all values were finite, all validity flags were true, the overall range was
`[-8.375, -0.2705078125]`, and the four frame/view standard deviations were
approximately `[2.121, 2.435, 2.096, 2.394]`. The old positive-range smoke was
the pre-fix detection result and is superseded.

All eight shards completed and were merged into
`libero_pseudo_depth_v1/merged`. The dense array is
`float16 [277713,2,112,112]`; exactly 69,429 frame indices are valid, matching
global stride 4. A 1,024-sample audit found all finite values, overall range
`[-10.6953125, -0.0]`, no positive values, and nontrivial per-image variation.
The package manifest marks the signal training-only and online inference false.

## Formal replan latency

The formal all-layer latency benchmark is complete. P50/P95 results in
milliseconds are:

| Variant | P50 | P95 |
| --- | ---: | ---: |
| Baseline | 271.55 | 281.42 |
| Target 2D | 371.37 | 394.39 |
| Target 3D | 371.32 | 397.01 |

The 3D branch adds effectively no median overhead over the 2D target branch
(`-0.05 ms` P50) and `2.62 ms` at P95. These numbers are the formal benchmark;
the CPU pseudo-depth smoke is not a latency measurement. However, the complete
target branch is `36.74%` slower than baseline at P50, so this result does
**not** pass the original 5% latency target.

Checkpoint-compatible sparse results are:

| Target path | P50 | Delta vs baseline |
| --- | ---: | ---: |
| all 25 KV layers, full module | 371.32 ms | +99.77 ms / +36.74% |
| KV stride 8 (layers 0,8,16,24) | 318.84 ms | +39.87 ms / +14.29% |
| strict efficient, one KV layer | 295.61 ms | +26.21 ms / +9.73% |

The strict endpoint uses an 8×8 view grid, shared visual projection, runtime
zero refinement, no runtime future token, eight current tokens, and one active
global KV layer. All trainable submodules remain in the state dict, so it loads
the full checkpoint strictly. A geometry-only profiling run still adds roughly
19–23 ms, showing that many small eager CUDA kernels in token construction now
dominate; KV fusion alone cannot reach 5%. The main scientific configuration
therefore remains full-capacity. The strict path is an explicit speed/quality
ablation, not a relabeling of the main method.

## RoboTwin blocker

The local unified RoboTwin store has 6,075,103 frames and all three 480×640 RGB
streams. Its metadata does not contain per-frame intrinsics,
world-to-camera transforms, or view validity. Online simulation can obtain K/T
from `TASK_ENV.get_obs()`, but offline training cannot reconstruct them from
the current RGB store without the original simulator observations.

Before RoboTwin target3d training, the following are still required:

- captured per-frame three-camera K/T and a validated geometry sidecar;
- target-only masks;
- Qwen text cache;
- RoboTwin Action Expert initialization;
- non-idle frame filter.

No placeholder K/T should be introduced.

## Next gates

1. Submit J1 full LIBERO training when an external 8-GPU allocation is
   available; the repository intentionally does not invoke the scheduler.
2. Run the J3 full-vs-efficient pilot before treating the strict endpoint as a
   deployable policy.
3. Fuse or compile the target-token construction kernels if a hard 5% latency
   gate remains necessary; do not remove 3D supervision merely to meet it.
4. Keep RoboTwin blocked until its masks, calibrated offline K/T, Qwen cache,
   Action Expert initialization, and non-idle filter exist.
