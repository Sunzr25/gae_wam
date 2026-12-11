# Target3D V5.4 root-cause audit (2026-08-09)

## Bottom line

The repeated failures did not have one common cause.  Three independent
classes of failure were interleaved:

1. infrastructure failures were reported as NCCL timeouts after another rank
   had already failed;
2. audit/evaluation contracts rejected or silently mis-described otherwise
   completed runs; and
3. the V5.1--V5.3 method had real gradient and shortcut defects, so a clean
   30k/1k run was not sufficient evidence that the intended 3D mechanism had
   learned.

The reproducible engineering defects below are fixed and covered by regression
tests.  The final project regression is `398 passed, 4 subtests passed`.
V5.4 is ready for a controlled 8-GPU 1k mechanism smoke, but the current
single-GPU random-data result is a scientific `NO_GO`, not a held-out policy
win.  Fixed-batch controls prove that the repaired mechanism can optimize;
they do not replace the distributional smoke or closed-loop evaluation.

## Why the earlier jobs appeared to fail in different places

### Disk full, then NCCL watchdog

The original rank-0 exception was `OSError: [Errno 28] No space left on
device` while TensorBoard and rollout MP4 writers were flushing.  Other ranks
then waited in a collective until the ten-minute NCCL watchdog expired.  The
NCCL traceback was therefore a secondary symptom, not a network root cause.

Fixes:

- TensorBoard, W&B and `Accelerator.end_training()` cleanup are best effort and
  preserve the first training exception;
- logging no longer uses Rich markup that hid `[train]`/`[eval]`/`[ckpt]`
  tags and padded each record excessively;
- smoke diagnostics write under `/tmp`, disable TensorBoard/W&B/video and skip
  checkpoints; and
- the shared filesystem currently has about 1.5 TiB free.

### Audit and evaluation failures after successful training

Several failures occurred after the optimizer had already completed:

- the training audit emitted schema v2 while the pipeline classifier accepted
  only schema v1;
- geometry-valid action statistics were divided by `high_teacher_count`
  instead of `action_supervised_count`;
- old log rows were treated as one step each although each row summarized ten
  optimizer steps;
- the checkpoint evaluator did not restore every non-tensor action behavior,
  and Hydra required `+` when a new checkpoint behavior key was absent from
  the evaluation task; and
- DeepSpeed group gradients were sampled after `engine.step()` had cleared
  them, creating misleading exact-zero diagnostics.
- V5.4 evaluation forced the action-utility runtime gate on even when the
  checkpoint contract had utility disabled, so model construction failed
  after otherwise successful training.
- rollout JSON was published by direct write; an interrupted worker could
  leave a truncated file which a scheduler mistook for completion.
- multi-task resume counted result filenames rather than canonical
  `(task_suite, task_id)` identities, so retries on another GPU could either
  finish early or never finish.
- a formal residual evaluation tolerated missing Target3D/residual state and
  kept random/zero initialization.

Fixes:

- window-aware logging records `window_steps`; the audit weights sums/counts
  by the true window and rejects duplicate steps;
- the classifier explicitly accepts training schema 1/2 and remains
  fail-closed for unknown schemas;
- checkpoint-run config resolution restores the complete inference behavior
  contract before model construction, while model load validates the embedded
  contract again; and
- DeepSpeed normal logs omit unavailable post-step group gradients, while the
  backward-only diagnostic reads gradients before the optimizer clears them.
- evaluation only enables utility routing for the routed arm; `off`,
  `current`, and `ungated` preserve the checkpoint contract;
- result JSON uses same-directory fsync plus atomic replace, and the task
  registry validates complete JSON/episode accounting by canonical identity;
  duplicates, invalid files, and unexpected tasks are archived rather than
  deleted or counted; and
- formal residual evaluation strictly requires non-empty, complete
  `target_geometry_module` and `target_action_residual_expert` states plus an
  embedded enabled behavior contract.  Training warm starts remain explicitly
  non-strict.

After correcting the aggregation, V5.3 remains a scientific `NO_GO`:
mean same-noise advantage is about `-1.63e-5`, positive coverage is `46.1%`,
and the far-shuffle gap is about `2.15e-4`.  The corrected result is weaker
than the earlier tail-row estimate, but it is now the reproducible result.

## Confirmed method defects

### The deformable 3D refinement was effectively frozen

Real FLUX.2 feature tokens had RMS about `776` and maxima near `2848`.
Feeding these directly into small BF16 refinement heads saturated both the
sigmoid uncertainty head and tanh reference-delta head.  In a real LIBERO
backward pass, all 28 refinement tensors had exact zero gradients and their
30k optimizer moments remained zero.

A parameter-free FP32 normalization is now applied only to refinement
predictor inputs.  On the same real batch:

- legacy path: refinement grad norm `0.000000`, zero tensors `28/28`;
- repaired path: refinement grad norm `0.011115`, with 23/28 tensors receiving
  non-zero gradients.

The remaining zero tensors are expected branches not used by that batch, not
the former saturation of every offset/weight/delta/uncertainty head.

### One teacher point was copied to all eight tokens

The historical visual-hull teacher selected one 3D point and expanded it to
all token slots.  This explicitly supervised collapse.  V5.4 selects one
mask-supported depth per foreground ray and greedily chooses spatially
distinct points; missing slots remain invalid rather than repeating a point.
Runtime still uses no mask, depth teacher or SAM.

New diagnostics report mean/min/max pairwise reference distance and the
fractions below 5 mm and 1 cm, so collapse can no longer be inferred from a
single screenshot or hidden by an average.

### The first multi-point repair still used an impossible ordered objective

After generating distinct visual-hull points, the inherited loss compared one
shared coarse reference and one shared 2D attention center against eight
*unordered* points index by index.  Teacher forcing also injected those
unordered points into nominal token slots.  With
`attention_token_offset_scale=0`, these objectives were mutually
inconsistent.

V5.4 now separates the contracts:

- coarse 3D and shared 2D attention learn the valid teacher-set centroid;
- final deformable references receive an unordered bidirectional set loss;
- multi-point semantic reliability and diagnostics are permutation invariant;
- teacher forcing uses the shared centroid; and
- only explicitly reconstructed/history-valid final references participate.

Plain Chamfer has another subtle failure: a perfectly collapsed prediction at
the center of a symmetric teacher set can have positive loss but exactly zero
gradient.  The final loss therefore combines bidirectional Chamfer with a
GPU-only deterministic balanced assignment.  Teacher points are canonically
sorted by detached XYZ and paired with stable token identities.  A synthetic
exact-collapse probe gives loss `0.443888` and gradient norm `1.178511` for
each of four tokens; permuting teacher input preserves both loss and each
token gradient.  Invalid/cardinality-mismatched sets remain finite.

The strict audit now gates the *final* set Chamfer and valid coverage.  It no
longer mistakes the easy coarse-centroid metric for final-reference accuracy,
and the config audit requires a positive set-matching loss weight.

### Workspace fallbacks contaminated action supervision

The earlier `geometry_valid` predicate was effectively “finite and visible”.
A projectable workspace fallback therefore counted as reconstructed 3D.  In
two 500-step controls it reported about `97.3%` geometry-valid while roughly
`40.2%` of rows were triangulation fallbacks.  The action expert was trained
against large amounts of invented geometry.

V5.4 now accepts only current valid triangulation or explicitly valid temporal
history.  Validity is preserved across native `TargetModuleOutput` state;
synthetic invalid history remains NaN/invalid and cannot upgrade a fallback.
On the repaired random smoke, action geometry validity is about `63%` while
fallback is about `37%`, showing that the false-valid population is actually
excluded rather than renamed.

### The action expert learned a semantic-token shortcut

In the old conditional-minus-null expert, a fixed-batch counterfactual audit
showed that shuffling only the learned target token changed the action loss,
while shuffling only the explicit XYZ reference changed almost nothing.  A
positive full-shuffle score therefore did not prove use of 3D coordinates.

V5.4 defines the residual as

`f(base, same target semantics + explicit XYZ) - f(base, same target semantics)`.

This makes a non-zero correction structurally require the explicit XYZ
increment while retaining semantic/geometry interaction.  On the deterministic
six-sample probe, the repaired expert reduced supervised action loss from
about `0.00897` to `0.00280` by step 100; the reference-only shuffle gap was
positive while the old expert's reference-only gap was approximately zero.

### BF16 destroyed small conditional and coordinate differences

Two separate subtractions were unsafe:

- subtracting two rounded BF16 action-head outputs could erase the protected
  conditional delta; and
- world reference and end-effector positions were cast to BF16 before
  subtraction (about 7.8 mm ULP near 1 m), despite the later MLP being FP32.

V5.4 uses a versioned `fp32_delta_v2` action-head difference and computes
reference/anchor/centroid/distance/relative coordinates in FP32.  The geometry
MLP uses the analytic bias-cancelled increment
`W2[SiLU(W1x+b1)-SiLU(b1)]`, preventing a large common bias from swallowing
the small coordinate signal.  Historical checkpoints retain `legacy_v1`.

### Invalid values and projection boundaries could poison otherwise valid rows

- invalid token/reference NaN/Inf is now removed before projection and also
  closes the corresponding validity bit;
- reliability routing and geometry-valid action supervision use the same
  finite condition as the expert;
- a row with no valid end-effector anchor is an exact geometry bypass rather
  than a world-origin condition; and
- projection denominators are bounded near the camera plane, while XY mask
  distance ignores depths below 1 cm and lets the frustum barrier move those
  points forward.

### Sparse DDP means were rank-local

For LIBERO (`GAS=1`), action, current-geometry and future-stream sparse losses
now reduce global numerator/count and compensate for DDP's later gradient
average.  This matches a single concatenated global batch even when some ranks
have no valid teacher.  RoboTwin keeps these switches off because its current
`GAS=8` recipe still lacks an exact numerator/count reduction over the entire
accumulation window.

## One-GPU mechanism evidence

All runs below used real LIBERO examples and the matched 30k ImageWAM base.

| Probe | Result | Interpretation |
|---|---:|---|
| fixed data, fixed diffusion noise, 100 steps | action loss about `0.00897 -> 0.00280` | implementation can optimize |
| fixed six examples, new noise/timestep each step, 500 steps | mean `L_off-L_on=+0.00374`; last half `+0.00477`; 20/20 windows positive | not merely memorizing one diffusion noise |
| random examples, action-only, 200 steps at `5e-4` | first-half advantage `-6.35e-6`, last-half `+3.24e-6` | weak positive trend, not a proof |
| random examples, joint target/action, 500 steps at `1e-4` | mean advantage `-0.99e-6`; reference-only gap `+1.31e-5`; cap saturation `0` | stable and XYZ-sensitive, but no action improvement yet |
| repaired V5.4, random examples, 500 steps, 5 cm ceiling | tail advantage `-2.56e-6`, coverage `48.4%`; final-set Chamfer `3.78 cm`; cap saturation `0` | numerically clean scientific `NO_GO` on one-card budget |
| repaired V5.4, fixed real batch/noise, 100 steps | set Chamfer `2.15 -> 1.77 cm`; action advantage `+0.00333` | set/refinement/action mechanism can optimize |
| same fixed control, set weight `0.05` instead of `0.01` | Chamfer `1.72 cm`, action advantage `+0.00253`, more sub-5-mm pairs | larger set weight is not an across-metric improvement; keep `0.01` |

The fixed-data run intentionally used a weak residual L2 and reached about
61% cap saturation in its latter half.  The formal recipe uses ten times the
raw-residual regularization; its 500-step joint smoke had zero cap saturation.

V5.4 also logs symmetric local reference perturbations at `+/-1/2/5 cm`.
These are no-grad diagnostics and do not alter training.  A far-shuffle gap
without ordered centimetre-scale gaps is not sufficient evidence of useful
3D sensitivity.

The random calibration also exposed an inherited representation mismatch.
Teacher sets had roughly `3--4 cm` mean radius/coarse-centroid error, while the
old proof allowed only `1.5 cm` total refinement.  Teacher reachability was
often only `3--8%`.  Raising the V5.4 safety ceiling to `5 cm` increased
tail reachability to about `54.2%`, while actual tail offsets stayed around
`1.7 mm` and cap saturation stayed zero.  The ceiling is not a requested
object size; it only makes correction feasible.  This value is now shared by
LIBERO/RoboTwin V5.4 and included in the checkpoint behavior ABI.

An actual checkpoint path was also exercised, not only mocked: one V5.4 step
trained, wrote a roughly 9.1 GB weights file plus 9.2 GB state, reloaded the
weights, resolved the evaluation behavior contract, and completed one LIBERO
`current` rollout.  The temporary 18 GB checkpoint/state was then removed;
the diagnostic log was retained.

## Formal eight-GPU 1k smoke result

The controlled V5.4 run
`target3d-v54-geometry-contrast-smoke1000-libero-seed42-r1` completed all
1,000 training steps with exit code zero.  Its step-1,000 weights, trainer
state, and all eight DeepSpeed rank states are complete.  The job was initially
reported as failed because the pipeline classifier's required-contract list
did not include the newly emitted `triangulated_reference_contract_active`
check.  The classifier correctly failed closed on that unknown check.  Adding
the missing required-contract name fixed the orchestration bug; an audit-only
recovery reused the completed checkpoint and finished with platform exit code
zero.

The scientific audit remains `NO_GO`.  The last 100 steps have action
advantage `4.892e-6` with `50.64%` positive coverage, reference-only shuffled
gap `1.207e-5` with `55.44%` coverage, and mask-near fraction `62.39%`.
Their gates are respectively `5e-4`, `60%`, `1e-3`, `80%`, and `64%`.
Geometry checks pass: coarse teacher error is `3.086 cm`, final-set symmetric
Chamfer is `3.584 cm`, valid set coverage is `27.896%`, and residual cap
saturation is zero.  Thus this run constructs usable geometry but does not
show that the action correction learned a strong or reliable dependence on
the explicit XYZ references.

A checkpoint-bound paired diagnostic then ran `off`, `current`, and `ungated`
on the same two absolute trials and initial states.  All three modes succeeded
on both episodes, and protocol/result-registry validation passed.  This 6/6
result validates execution and checkpoint loading only; the task is saturated
and the three modes tie, so it is not evidence of a V5.4 policy gain.

## Remaining limitations, not hidden as fixed bugs

- A 500-step one-GPU run sees too little of the 277,713-frame distribution to
  establish policy benefit.  The next claim boundary is the controlled 8-GPU
  1k smoke followed by paired closed-loop rollout.
- RoboTwin's explicit geometry increment currently chooses the nearest of two
  end-effectors.  Upstream tokens still encode both arms, but the hard nearest
  choice can jump discontinuously at the Voronoi boundary.  This is an
  inherited design, not an accidental implementation error; use a separately
  versioned all/soft-anchor representation before formal RoboTwin training.
- The prepared RoboTwin directory currently lacks the actual
  `robotwin_target_geometry_clean_v1` sidecar, so real-data left/right anchor
  and three-camera projection coverage are not yet auditable.
- RoboTwin still uses `GAS=8`; the current global sparse reduction is exact
  across ranks for each microstep, not over an entire accumulation window.
  Its global-reduction switches therefore remain fail-closed/off.
- The warm-start 1k smoke is a mechanism test only.  A positive smoke is
  followed by a fresh, single-stage V5.4 run; the final model does not require
  sequential geometry then policy training.

## Executed gate and next decision

The one-job training, strict audit, and paired `off/current/ungated` rollout
entrypoint is:

```bash
cd /data/user/mask3dimagewam/maskimagewam
bash scripts/flux2/run_target3d_v54_geometry_contrast_smoke1000_libero_pipeline.sh
```

Training or contract failure prevents evaluation.  A valid scientific
`NO_GO` is recorded separately from platform failure, and the diagnostic
rollout can still run when configured to do so.  The formal 1k run exercised
this path end to end and returned platform success with a persisted scientific
`NO_GO`.  Do not extend that checkpoint as if the mechanism had passed; the
next experiment must address sparse high-quality geometry/action supervision
and weak local XYZ sensitivity under held-out batches.
