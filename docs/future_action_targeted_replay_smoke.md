# Future–Action Consequence Targeted Replay Smoke

Date: 2026-08-31  
Scope: implementation plus 16-identity / 32-arm-run smoke only  
Formal 320-identity replay: **not started**

## Executive result

The targeted-replay mechanism itself works:

- the image-edit endpoint and the action chunk use the same 16-step temporal
  horizon;
- diagnostic endpoint decoding does not change the deployed action output;
- a simulator snapshot can be restored exactly and forked into a fixed
  16-action open-loop execution;
- the actual target-object pose is read directly from the simulator in world
  metres;
- the visual and executed effects are compared in the same 2D and 3D effect
  conventions;
- 8 preregistered contact sheets were generated without selecting examples by
  success or by metric.

The smoke also exposed a sampling limitation that should be fixed before the
640-run experiment: all 16 identities probe the first policy call after the
30-step wait, and none of the 32 first action chunks physically displaced the
target object. The current smoke can detect the valid mismatch pattern
"visual endpoint implies target motion, executed action leaves the target
unchanged", but a full study using only this phase would poorly cover actual
manipulation consequences. Therefore the implementation contracts pass, while
the current sampling protocol is not yet recommended for the full 320.

```text
TEMPORAL_HORIZON_VERIFIED
ACTION_EQUIVALENCE_VERIFIED
SNAPSHOT_RESTORE_VERIFIED
EFFECT_COORDINATES_VERIFIED
PIPELINE_READY_FOR_FULL_320: NOT_READY
STOP
WAIT FOR USER APPROVAL
```

## 1. Temporal-horizon contract

The correct diagnostic horizon is 16 actions.

Evidence from the resolved paper-matched ImageWAM configuration:

- `data.train.num_frames = 17`;
- `action_video_freq_ratio = 1`;
- `endpoint_frames_only = true`;
- `EVALUATION.action_horizon = 16`.

The dataset code maps endpoint-only image observations to
`[0, num_frames - 1]` and sets `action_size = num_frames - 1`. Therefore the
two edited images are at `t` and `t+16`, while the corresponding action labels
are the 16 actions from `t` through `t+15`. The FLUX.2 action path allocates an
action tensor of shape `[batch, action_horizon, action_dim]`.

Relevant evidence:

- `src/gae_wam/datasets/lerobot/robot_video_dataset.py:75-84`
- `src/gae_wam/datasets/lerobot/base_lerobot_dataset.py:217-239`
- `src/gae_wam/models/backbones/imagewam.py:10929-10982`
- paper-matched resolved eval config lines `98`, `100`, `141`, and `280`

Normal closed-loop evaluation replans after 12 actions. That is intentionally
not used for the diagnostic fork: the diagnostic executes the full 16-action
chunk so that `I_exec_future` and `I_hat_future` refer to the same `t+16`
endpoint.

## 2. Diagnostic inference without policy modification

`infer_action_and_endpoint` performs these operations in order:

1. call the unchanged public `model.infer_action`;
2. detach, clone, and move the resulting action to CPU;
3. independently call `infer_video_flux2` to decode one edited endpoint;
4. return the already-copied action and the decoded image.

The image output has no path back into the action call. The resolved
paper-matched models also have action-conditioned editing disabled. The
runner rejects any runtime with a GeoEffect effect head or Target3D module
enabled. Loading the GeoEffect checkpoint reported that its training-only
effect heads were ignored by the base inference configuration.

Evidence:

- `src/gae_wam/diagnostics/future_action.py:42-97`
- `scripts/analysis/run_future_action_targeted_replay.py:299-314`

Real-input contract result:

| Check | Result |
|---|---:|
| Real model inputs | 32 |
| Required minimum | 20 |
| `max_abs_error(a_original, a_diagnostic)` | 0.0 |
| Mean absolute error | 0.0 |

This is exact equality, not merely equality under the runner's `1e-6` guard.

## 3. Snapshot fork and exact replay

An initial implementation using LIBERO's `get_sim_state()` was insufficient.
That compatibility state contains only time, `qpos`, and `qvel`. On one layout
identity, a repeated chunk differed by `1.91e-5` in full simulator state and by
one RGB level even though the target pose was unchanged.

The implemented snapshot now includes:

- MuJoCo `mjSTATE_INTEGRATION`, including control and solver
  `qacc_warmstart` state;
- environment `timestep`, `cur_time`, and `done`;
- controller goals and interpolator state;
- observable timing/cache state;
- Python, NumPy, Torch, and CUDA RNG state.

Evidence: `src/gae_wam/diagnostics/targeted_replay.py:14-184`.

Final 32-run result:

| Check | Maximum error |
|---|---:|
| Snapshot restore, flattened state | 0.0 |
| Snapshot restore, RGB | 0 |
| Repeated 16-action execution, full state | `8.92e-15` |
| Repeated 16-action execution, RGB | 0 |
| Repeated target-object world position | 0.0 m |

The remaining state difference is machine-level floating-point roundoff; it
does not change a rendered pixel or the target pose.

## 4. Frozen sampling manifest

The manifest was written before model inference and does not contain a success
or failure field:

`artifacts/future_action_targeted_replay/v1/sampling_manifest.json`

Full primary list, generated but **not executed**:

- 40 canonical base tasks;
- one Standard identity and one identity from each of seven LIBERO-Plus axes
  per task;
- 320 unique identities total;
- fixed initial-state index 0;
- no outcome-conditioned inclusion.

The seven Plus axes are Background, Camera, Language, Light, Layout, Robot
Initial State, and Sensor Noise.

Smoke list:

- 16 identities from four tasks spanning all four LIBERO suites;
- Standard, Camera Viewpoints, Objects Layout, and Robot Initial States;
- Plus difficulty levels 1, 2, 4, and 5;
- exactly the same identities used by ImageWAM and GeoEffect.

The runner refuses a non-smoke manifest section unless an explicit full-run
flag is provided and limits an unapproved smoke to at most 32 identities.
No full-run flag was used.

## 5. Effect-space contract

### 5.1 Visual-implied effect

`g_visual` reuses the exact V1 training-time
`TargetGeometryEffectTeacher` on the current and decoded endpoint masks:

- 2D: per-view `[du, dv, dlog(area)]` in normalized image coordinates;
- 3D: world-frame `[dx, dy, dz] / [0.20, 0.20, 0.20]`.

### 5.2 Executed effect

- `g_exec_2d` uses the same mask-moment implementation on exact simulator
  instance masks before and after the open-loop chunk;
- `g_exec_3d` is read from the target body's `body_xpos_after - body_xpos_before`
  in world metres, then normalized by the same 0.20 m scale;
- the reported 3D L2 metric converts `g_visual_3d` back to metres before
  comparison.

Evidence:

- `src/gae_wam/models/backbones/geometric_effect_alignment.py:41-48`
- `src/gae_wam/models/backbones/geometric_effect_alignment.py:100-166`
- `src/gae_wam/models/backbones/geometric_effect_alignment.py:526-534`
- `src/gae_wam/diagnostics/effect_consistency.py:16-129`
- `scripts/analysis/run_future_action_targeted_replay.py:211-236,438-550`

The existing relative-displacement unit test confirms that a world translation
of `[0.02, 0.04, -0.01]` m becomes the normalized label
`[0.10, 0.20, -0.05]`; it passed together with all targeted-replay tests.

## 6. Smoke observations

These numbers validate data flow only. They are not paper statistics and must
not be interpreted as a model ranking.

| Arm | Runs | Valid 2D | Valid 3D | Nonzero disagreement | Mean valid `E_VA,2D` |
|---|---:|---:|---:|---:|---:|
| ImageWAM | 16 | 14 | 1 | 11 | 0.05164 |
| GeoEffect | 16 | 15 | 2 | 13 | 0.05193 |
| Total | 32 | 29 | 3 | 24 | — |

Additional QA:

- SAM3 current-mask vs simulator-mask IoU: median `0.964`, mean `0.651`;
- 43/64 camera views pass the `IoU >= 0.30` target-identity guard;
- visual 3D was valid in only 3/32 runs, consistent with the known sparse V1
  teacher but too small for a model comparison;
- target-body lookup succeeded for all 32 runs and used the expected four
  manipulands;
- all 32 executed target translations were exactly zero at this first-replan
  horizon;
- nevertheless 24/32 decoded endpoints implied a nonzero target effect,
  demonstrating that the pipeline can observe a future/action consequence
  disagreement;
- no NaN, malformed coordinate, or wrong action length was observed.

Auxiliary image metrics:

| Arm | Predicted vs executed MAE / PSNR | Predicted vs demo MAE / PSNR |
|---|---:|---:|
| ImageWAM | 10.293 / 19.827 dB (`n=16`) | 15.069 / 17.710 dB (`n=4`) |
| GeoEffect | 10.243 / 19.825 dB (`n=16`) | 15.473 / 17.649 dB (`n=4`) |

Manual inspection of all eight Standard contact sheets found coherent edited
endpoint images rather than decoder corruption. The demo endpoint is available
only for Standard identities; Plus identities deliberately do not borrow an
unmatched Standard demonstration.

## 7. Contact sheets and artifacts

Eight automatically selected sheets are under:

`artifacts/future_action_targeted_replay/v1/smoke/contact_sheets/`

Each sheet contains:

```text
Current | Predicted Future
Executed Future | Demo Future
```

and records the instruction, action summary, `g_visual`, `g_exec`, and
`E_VA`. They cover four tasks and both arms. No metric or rollout outcome was
used to choose them.

Primary machine-readable outputs:

- `artifacts/future_action_targeted_replay/v1/smoke/replay_index.json`
- `artifacts/future_action_targeted_replay/v1/smoke/metrics_summary.json`
- per-run `record.json`, `metrics.json`, `action_chunk.npy`, masks, geometry,
  and the three endpoint PNGs.

Storage is 13.9 MiB for 339 files. No MP4 and no intermediate 16-step frame
sequence was saved.

## 8. Code and validation

Added implementation:

- `src/gae_wam/diagnostics/future_action.py`
- `src/gae_wam/diagnostics/targeted_replay.py`
- `src/gae_wam/diagnostics/effect_consistency.py`
- `scripts/analysis/build_future_action_sampling_manifest.py`
- `scripts/analysis/run_future_action_targeted_replay.py`
- `scripts/analysis/segment_future_action_replay_sam3.py`
- `scripts/analysis/analyze_future_action_targeted_replay.py`
- `tests/test_future_action_targeted_replay.py`

Validation completed:

- 4 targeted-replay unit tests;
- V1 relative 3D displacement/normalization test;
- Python compilation of all new modules in their respective environments;
- 32 real diagnostic inference calls;
- 64 open-loop executions, because every chunk was repeated once for the
  replay determinism contract.

Final focused test result: `5 passed`.

No model was trained, no checkpoint was modified, no benchmark protocol was
overwritten, and no 320-identity replay was launched.

## 9. Why full-320 remains gated

The code path is operational, but the current first-replan-only primary probe
undersamples the part of an episode in which the target is grasped and moved.
Launching 640 runs now would mostly measure whether the visual branch
prematurely imagines object motion during approach, not the broader question
of whether predicted actions realize predicted manipulated-object outcomes.

Recommended next action, only after explicit approval:

1. keep the frozen 320 identity list unchanged;
2. preregister fixed later replan indices independent of success/failure and
   model metrics;
3. run a second 4–8 identity paired smoke from shared later-state snapshots;
4. require at least several nonzero simulator target translations and verify
   the sign and magnitude of 2D/3D consequence metrics there;
5. only then decide whether the full study uses one phase-balanced state per
   identity or a separately reported initial-state plus later-state design.

This recommendation changes state coverage, not identity inclusion, and does
not use success/failure to cherry-pick samples.

```text
STOP
WAIT FOR USER APPROVAL
```
